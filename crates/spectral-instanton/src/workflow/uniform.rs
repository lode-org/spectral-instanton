//! The rate on a uniform grid in imaginary time, as a route of the `rate`
//! command.
//!
//! The orbit is an unchirped cosine series and the determinant that of its Hill
//! matrix ([`crate::uniform_ln_kappa_refined_with`]). The Hessians of the
//! matrix are interpolated between nested grids. Its target of `ln κ` is
//! [`TARGET`], that of the chirped route, and not the tighter one of the
//! library.

use super::*;
use crate::ChirpMap;

/// Target of `ln κ`. The library solves to [`crate::ln_kappa_target`].
const TARGET: f64 = 5e-5;

/// How the orbit is laid out in imaginary time.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum RateRoute {
    /// A chirped cosine series with its nodes near the fast part of the orbit.
    #[default]
    Chirped,
    /// A cosine series on a uniform grid.
    Uniform,
}

/// The bar of the uniform route is an estimate, so `certified` keeps the
/// chirped one. The Eckart barrier and the surrogate have routes of their own.
pub(super) fn validate(config: &WorkflowConfig) -> Result<(), SiError> {
    if config.route == RateRoute::Chirped {
        return Ok(());
    }
    if config.strictness == Strictness::Certified {
        return Err(SiError::value(
            "route = \"uniform\" needs strictness = \"production\"",
        ));
    }
    if config.determinant != crate::DeterminantRoute::Direct {
        return Err(SiError::value(
            "route = \"uniform\" interpolates its own Hessians and takes no determinant setting",
        ));
    }
    if config.orbit.is_some() {
        return Err(SiError::value(
            "route = \"uniform\" has its own search for the orbit and takes no orbit setting",
        ));
    }
    if matches!(
        config.pes,
        PesConfig::Eckart { .. } | PesConfig::Gpridge { .. }
    ) {
        return Err(SiError::value(
            "route = \"uniform\" needs a proton, cbe, rgpot or potlibc surface",
        ));
    }
    Ok(())
}

/// The row of one temperature. `kelvin` is the temperature whose `β` is
/// solved, `nominal` the one that the row reports. `found_orbit` gets the
/// solved orbit. `keep_orbit` gets the orbit of an accepted rate and returns
/// the gradients that it took.
pub(super) fn record<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    nominal: f64,
    kelvin: f64,
    started: Instant,
    mut found_orbit: impl FnMut(&[f64], usize, ChirpMap) -> Result<(), SiError>,
    keep_orbit: impl FnOnce(&mut P, &CosineOrbit<'_>) -> Result<u64, SiError>,
) -> Result<(RateRecord, u64), SiError> {
    let hill = crate::HillOptions::default()
        .with_interpolation(true)
        .with_ln_kappa_target(Some(TARGET))?;
    let plain = ChirpMap::plain(0.5 * std::f64::consts::PI)?;
    let rate = crate::uniform_ln_kappa_refined_with(
        pes,
        system,
        kelvin,
        0,
        None,
        &crate::OrbitOptions::default(),
        &hill,
        |coeff, k_count| found_orbit(coeff, k_count, plain),
    )?;
    let largest = crate::hill::LN_KAPPA_CERTIFICATION_BAR;
    if rate.bar.is_nan() || rate.bar > largest {
        return Err(SiError::runtime(format!(
            "uniform ln kappa bar {:.6e} exceeds certification bar {largest:.6e}",
            rate.bar
        )));
    }
    let kept = keep_orbit(pes, &CosineOrbit::from_uniform(&rate)?)?;
    let orbit_bar = hill.action_tolerance() + rate.orbit_response.charge();
    let saddle_hvps = rate.saddle_hvps + rate.rayleigh_hvps;
    let row = RateRecord {
        temperature_k: nominal,
        status: "ok",
        formula: Some(RateFormula::Gaussian),
        ln_kappa: Some(rate.log_kappa),
        stopping_bar: StoppingBar {
            total: Some(rate.bar),
            determinant: Some(rate.bar - orbit_bar),
            orbit: Some(orbit_bar),
            ..StoppingBar::default()
        },
        evaluations: Evaluations {
            forces: rate.forces + kept,
            hvps: rate.hvps,
            saddle_hvps,
            orbit_hvps: rate.orbit_hvps,
            determinant_hvps: rate.hvps - saddle_hvps - rate.orbit_hvps,
            ..Evaluations::default()
        },
        components: RateComponents {
            action: Some(rate.action),
            log_determinant: Some(rate.log_det),
            phase: Some(rate.phase),
            rotation: Some(rate.log_rot),
            stable_modes: Some(rate.log_2sinh),
        },
        orbit: OrbitSummary {
            cosines: Some(rate.k_count),
            newton_steps: Some(rate.newton.len()),
            // `uniform_ln_kappa_refined_with` refuses every other index.
            morse_index: Some(1),
            ..OrbitSummary::default()
        },
        wall_seconds: started.elapsed().as_secs_f64(),
        ..RateRecord::default()
    };
    Ok((row, rate.orbit_forces + kept))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::CallTally;
    use crate::CoupledWell;

    /// The three rows of the coupled well, with the calls that the surface
    /// received. A `monitored` run reports the engine's own count, as rgpot does.
    fn rows(monitored: bool) -> (Vec<RateRecord>, [u64; 3]) {
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [300.0, 150.0, 100.0]
                route = "uniform"
                [system]
                name = "proton"
                [pes]
                kind = "proton"
            "#,
        )
        .expect("config");
        let mut report = execute(&config, WorkflowCommand::Rate).expect("report");
        report.results.clear();
        let geometry = Geometry {
            symbols: vec!["H".to_string()],
            coordinates_bohr: vec![0.0, 0.0],
            masses_au: crate::coupled_masses(),
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; 2],
        };
        let mut well = CoupledWell::new(1.0);
        let mut pes = CallTally::new(&mut well);
        let saddle = pes.evaluate(&geometry.coordinates_bohr, 1, 2, 0).energy[0];
        let monitor = |pes: &mut CallTally<'_, CoupledWell>| SurfaceSnapshot {
            force_calls: monitored.then_some(pes.geometries),
            ..SurfaceSnapshot::default()
        };
        run_generic_monitored(
            &config,
            WorkflowCommand::Rate,
            &geometry,
            saddle,
            &mut pes,
            &mut report,
            monitor,
            |_, _, _, _, _| Ok(Some(0.0)),
        );
        let calls = [pes.geometries, pes.gradients, pes.products];
        for row in &report.results {
            assert_eq!(row.status, "ok", "{:?}", row.refusal);
            assert_eq!(row.formula, Some(RateFormula::Gaussian));
        }
        (report.results, calls)
    }

    #[test]
    fn the_bend_is_integrated_on_this_route_only_when_the_file_asks() {
        let integrates = |settings: &str| {
            let config: WorkflowConfig = toml::from_str(&format!(
                r#"
                    temperatures = [300.0]
                    {settings}
                    [system]
                    name = "h-ch4"
                    molecule = true
                    [pes]
                    kind = "cbe"
                    library = "libcbe.so"
                "#
            ))
            .expect("config");
            integrates_bend(&config)
        };
        assert!(integrates(""));
        assert!(!integrates("route = \"uniform\""));
        assert!(integrates("route = \"uniform\"\nbend_integral = true"));
        assert!(!integrates("bend_integral = false"));
    }

    fn sum(rows: &[RateRecord], count: fn(&Evaluations) -> u64) -> u64 {
        rows.iter().map(|row| count(&row.evaluations)).sum()
    }

    #[test]
    fn the_rows_report_every_call_that_the_surface_receives() {
        let (rows, [geometries, _, products]) = rows(false);
        assert_eq!(rows.len(), 3);
        for row in &rows {
            let calls = &row.evaluations;
            assert_eq!(
                calls.hvps,
                calls.saddle_hvps + calls.orbit_hvps + calls.determinant_hvps
            );
            assert!(calls.solver_force_requests.is_none());
        }
        assert_eq!(sum(&rows, |calls| calls.forces), geometries);
        assert_eq!(sum(&rows, |calls| calls.hvps), products);
    }

    #[test]
    fn a_monitored_surface_separates_the_gradients_that_the_solver_asked_for() {
        let (rows, [geometries, gradients, _]) = rows(true);
        assert!(gradients < geometries);
        assert_eq!(sum(&rows, |calls| calls.forces), geometries);
        let requests = sum(&rows, |calls| {
            calls.solver_force_requests.expect("requests")
        });
        assert_eq!(requests, gradients);
    }
}
