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
/// solved, `nominal` the one that the row reports. `found_orbit` gets each
/// solved orbit, and that of the rate last. `keep_orbit` gets the orbit of an
/// accepted rate and returns the gradients that it took.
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
    let rate =
        crate::cbe::uniform_ln_kappa_watched(pes, system, kelvin, &hill, |coeff, k_count| {
            found_orbit(coeff, k_count, plain)
        })?;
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
            // `uniform_ln_kappa_watched` refuses every other index.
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

    const TEMPERATURES: [f64; 6] = [300.0, 150.0, 100.0, 60.0, 50.0, 45.0];

    fn proton(route: &str) -> WorkflowConfig {
        toml::from_str(&format!(
            r#"
                temperatures = {TEMPERATURES:?}
                route = "{route}"
                kb_convention = "pre_codata"
                [system]
                name = "proton"
                [pes]
                kind = "proton"
            "#
        ))
        .expect("config")
    }

    /// The rows of the coupled well, with the calls that the surface
    /// received. A `monitored` run reports the engine's own count, as rgpot does.
    fn rows(monitored: bool) -> (Vec<RateRecord>, [u64; 3]) {
        let config = proton("uniform");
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

    /// At 50 K the determinant asks for a smaller residual, so the orbit is
    /// solved twice.
    #[test]
    fn the_orbit_beside_the_rate_is_the_one_that_was_solved_last() {
        let mut well = CoupledWell::new(1.0);
        let system = ColdSystem {
            masses: &crate::coupled_masses(),
            x_ts: &[0.0, 0.0],
            e_ts: well.evaluate(&[0.0, 0.0], 1, 2, 0).energy[0],
            molecule: false,
            periodic: false,
        };
        let (mut found, mut kept) = (Vec::new(), Vec::new());
        record(
            &mut well,
            &system,
            50.0,
            crate::spectral::pre_codata_kelvin(50.0),
            Instant::now(),
            |coeff, _, _| {
                found.push(coeff.to_vec());
                Ok(())
            },
            |_, orbit| {
                kept = orbit.coeff.to_vec();
                Ok(0)
            },
        )
        .expect("a rate");
        assert_eq!(found.len(), 2);
        assert_ne!(found[0], found[1]);
        assert_eq!(found[1], kept);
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

    #[test]
    fn only_a_pair_of_extra_modes_of_a_molecule_points_to_the_bend() {
        let applies = |pes: &str, molecule, x_ts: &[f64], found| {
            let config: WorkflowConfig = toml::from_str(&format!(
                r#"
                    temperatures = [55.0]
                    route = "uniform"
                    [system]
                    name = "three atoms"
                    molecule = {molecule}
                    [pes]
                    {pes}
                "#
            ))
            .expect("config");
            let system = ColdSystem {
                masses: &[1837.0; 9],
                x_ts,
                e_ts: 0.0,
                molecule,
                periodic: false,
            };
            bend_may_apply(&config, &system, &SiError::index(1, found))
        };
        let cbe = "kind = \"cbe\"\nlibrary = \"libcbe.so\"";
        let bent = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let straight = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0];
        assert!(applies(cbe, true, &bent, 3));
        for found in [0, 2, 4, 5] {
            assert!(!applies(cbe, true, &bent, found), "index {found}");
        }
        assert!(!applies(cbe, true, &straight, 3));
        assert!(!applies(cbe, false, &bent, 3));
        let turn = format!("{cbe}\n[internal_rotation]\naxis = [0, 1]\nrotor = [2]\nframe = [0]\n");
        assert!(
            !applies(&turn, true, &bent, 3),
            "the two integrals exclude each other"
        );
        assert!(!applies("kind = \"proton\"", true, &bent, 3));
    }

    /// Below 57.52 K the straight orbit of H + CH4 is unstable against its
    /// bend.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn a_refused_bent_orbit_names_the_bend_integral() {
        let _serial = crate::cbe::CBE_TEST_LOCK.lock().expect("CBE test lock");
        let config: WorkflowConfig = toml::from_str(
            r#"
                temperatures = [55.0]
                route = "uniform"
                kb_convention = "pre_codata"
                [system]
                name = "h-ch4"
                molecule = true
                [pes]
                kind = "cbe"
                library = "libcbe.so"
            "#,
        )
        .expect("config");
        let bytes =
            fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/cbe_saddle_x.f64"))
                .expect("saddle");
        let geometry = Geometry {
            symbols: ["H", "C", "H", "H", "H", "H"].map(str::to_string).to_vec(),
            coordinates_bohr: bytes
                .chunks_exact(8)
                .map(|value| f64::from_le_bytes(value.try_into().expect("f64")))
                .collect(),
            masses_au: crate::cbe::masses().to_vec(),
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; 18],
        };
        let mut pes = crate::cbe::CbePes::open_located().expect("libcbe");
        let saddle = pes.evaluate(&geometry.coordinates_bohr, 1, 18, 0).energy[0];
        let mut report = execute(&proton("uniform"), WorkflowCommand::Rate).expect("report");
        report.results.clear();
        run_generic_monitored(
            &config,
            WorkflowCommand::Rate,
            &geometry,
            saddle,
            &mut pes,
            &mut report,
            |_| SurfaceSnapshot::default(),
            |_, _, _, _, _| Ok(Some(0.0)),
        );
        let row = &report.results[0];
        let refusal = row.refusal.as_ref().expect("a refused row");
        assert_eq!(refusal.kind, "morse-index");
        assert!(row.bend.is_none());
        assert!(refusal.reason.contains("index 3"), "{}", refusal.reason);
        assert!(refusal.reason.ends_with(BEND_SKIPPED), "{}", refusal.reason);
    }

    fn sum(rows: &[RateRecord], count: fn(&Evaluations) -> u64) -> u64 {
        rows.iter().map(|row| count(&row.evaluations)).sum()
    }

    #[test]
    fn the_rows_report_every_call_that_the_surface_receives() {
        let (rows, [geometries, _, products]) = rows(false);
        assert_eq!(rows.len(), TEMPERATURES.len());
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

    /// The search stopped after 200 steps at 60 K. At 50 K and 45 K an almost
    /// free mode of the two kinks turned the residual of the orbit into an
    /// error of 2e-2 and into a wrong index.
    #[test]
    fn a_cold_double_well_agrees_with_the_chirped_route() {
        let rates = |route| {
            execute(&proton(route), WorkflowCommand::Rate)
                .expect("report")
                .results
        };
        for (uniform, chirped) in rates("uniform").iter().zip(&rates("chirped")) {
            let kelvin = uniform.temperature_k;
            assert_eq!(uniform.status, "ok", "{kelvin} K: {:?}", uniform.refusal);
            assert_eq!(chirped.status, "ok", "{kelvin} K: {:?}", chirped.refusal);
            let gap = (uniform.ln_kappa.unwrap() - chirped.ln_kappa.unwrap()).abs();
            let bars = uniform.stopping_bar.total.unwrap() + chirped.stopping_bar.total.unwrap();
            assert!(gap <= bars, "{kelvin} K: {gap:e} against {bars:e}");
        }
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
