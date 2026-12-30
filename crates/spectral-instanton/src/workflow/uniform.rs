//! The rate on a uniform grid in imaginary time, as a route of the `rate`
//! command.
//!
//! The orbit is an unchirped cosine series and the determinant that of its Hill
//! matrix ([`crate::uniform_ln_kappa_refined_with`]). The Hessians of the
//! matrix are interpolated between nested grids. It is solved to half of the
//! target in the configuration, as the chirped route is, and not to the tighter
//! [`crate::ln_kappa_target`] of the library.

use super::*;
use crate::ChirpMap;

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

/// The row of one temperature, solved to `target`. `kelvin` is the temperature whose `β` is
/// solved, `nominal` the one that the row reports. `found_orbit` gets each
/// solved orbit, and that of the rate last. `keep_orbit` gets the orbit of an
/// accepted rate and returns the gradients that it took.
pub(super) fn record<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    target: f64,
    nominal: f64,
    kelvin: f64,
    started: Instant,
    mut found_orbit: impl FnMut(&[f64], usize, ChirpMap) -> Result<(), SiError>,
    keep_orbit: impl FnOnce(&mut P, &CosineOrbit<'_>) -> Result<u64, SiError>,
) -> Result<(RateRecord, u64), SiError> {
    let hill = crate::HillOptions::default()
        .with_interpolation(true)
        .with_ln_kappa_target(Some(0.5 * target))?;
    let plain = ChirpMap::plain(0.5 * std::f64::consts::PI)?;
    let rate =
        crate::cbe::uniform_ln_kappa_watched(pes, system, kelvin, &hill, |coeff, k_count| {
            found_orbit(coeff, k_count, plain)
        })?;
    let limited = rate.bar - rate.energy_bar.unwrap_or(0.0);
    if limited.is_nan() || limited > target {
        return Err(SiError::runtime(format!(
            "uniform ln kappa bar {limited:.6e} exceeds certification bar {target:.6e}"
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
            determinant: Some(limited - orbit_bar),
            orbit: Some(orbit_bar),
            energies: rate.energy_bar,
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
    Ok((row, rate.orbit_forces + rate.action_forces + kept))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::CallTally;
    use crate::{CoupledWell, PesDeriv};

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
            |_, _, _, _, _| Ok(ProductError::Estimate(Some(0.0))),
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
            crate::hill::LN_KAPPA_CERTIFICATION_BAR,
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
            |_, _, _, _, _| Ok(ProductError::Estimate(Some(0.0))),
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
        // No row counts the gradient that shows the geometry to be stationary.
        assert_eq!(sum(&rows, |calls| calls.forces), geometries - 1);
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
        assert_eq!(sum(&rows, |calls| calls.forces), geometries - 1);
        let requests = sum(&rows, |calls| {
            calls.solver_force_requests.expect("requests")
        });
        assert_eq!(requests, gradients - 1);
    }

    /// A free nonlinear molecule whose light atom goes from one heavy atom to
    /// the other. Its bend is doubly degenerate and softens away from the
    /// saddle, and the straight orbit has index 3 at 120 K. Three light atoms
    /// on one side make the bent orbits distinct.
    struct SoftBend;

    impl SoftBend {
        /// Springs at rest at the saddle: two atoms and the stiffness.
        const SPRINGS: [(usize, usize, f64); 13] = [
            (0, 2, 0.2),
            (0, 3, 0.3),
            (0, 4, 0.3),
            (0, 5, 0.3),
            (3, 4, 0.1),
            (4, 5, 0.1),
            (5, 3, 0.1),
            (3, 2, 0.1),
            (4, 2, 0.1),
            (5, 2, 0.1),
            (1, 3, 0.0005),
            (1, 4, 0.0005),
            (1, 5, 0.0005),
        ];

        fn geometry() -> Geometry {
            let half = 0.75_f64.sqrt() * 1.8;
            let coordinates_bohr = vec![
                0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 5.0, 1.8, 0.0, -0.7, -0.9, half, -0.7,
                -0.9, -half, -0.7,
            ];
            let masses = [12.0, 1.0, 12.0, 1.0, 1.0, 1.0];
            Geometry {
                symbols: ["C", "H", "C", "H", "H", "H"].map(String::from).to_vec(),
                coordinates_bohr,
                masses_au: masses.iter().flat_map(|m| [m * 1822.89; 3]).collect(),
                cell_angstrom: [0.0; 9],
                periodic_axes: [false; 3],
                fixed: vec![false; 18],
            }
        }

        fn at(x: &[f64]) -> (f64, Vec<f64>) {
            let mut gradient = vec![0.0; x.len()];
            let distance = |x: &[f64], i: usize, j: usize| {
                (0..3)
                    .map(|a| (x[3 * i + a] - x[3 * j + a]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            };
            let mut pull = |i: usize, j: usize, slope: f64| {
                let r = distance(x, i, j);
                for a in 0..3 {
                    let part = slope * (x[3 * i + a] - x[3 * j + a]) / r;
                    gradient[3 * i + a] += part;
                    gradient[3 * j + a] -= part;
                }
            };
            let (broken, formed, heavy) = (distance(x, 0, 1), distance(x, 1, 2), distance(x, 0, 2));
            let tanh = (0.5 * (broken - formed)).tanh();
            let rise = 0.5 * (1.0 - tanh * tanh);
            let (stretch, bent) = (broken + formed - 5.0, broken + formed - heavy);
            let soft = 0.02 - 0.046 * tanh * tanh;
            let mut energy = 0.02 * (1.0 - tanh * tanh)
                + 0.05 * stretch * stretch
                + soft * bent
                + 0.05 * bent * bent;
            let along = -2.0 * tanh * rise * (0.02 + 0.046 * bent);
            let across = 0.1 * stretch + soft + 0.1 * bent;
            pull(0, 1, across + along);
            pull(1, 2, across - along);
            pull(0, 2, -soft - 0.1 * bent);
            let start = Self::geometry().coordinates_bohr;
            for (i, j, stiffness) in Self::SPRINGS {
                let change = distance(x, i, j) - distance(&start, i, j);
                energy += 0.5 * stiffness * change * change;
                pull(i, j, stiffness * change);
            }
            (energy, gradient)
        }
    }

    impl Pes for SoftBend {
        fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let (energy, gradients): (Vec<_>, Vec<_>) =
                xs.chunks_exact(n_dof).map(Self::at).unzip();
            PesDeriv {
                energy,
                gradient: (deriv > 0).then(|| gradients.concat()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let step = 5.0e-3 / v.iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut out = vec![0.0; x.len()];
            for (at, weight) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
                let moved: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + at * step * v).collect();
                for (out, g) in out.iter_mut().zip(Self::at(&moved).1) {
                    *out += weight * g / (12.0 * step);
                }
            }
            Ok(out)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The rows of the soft bend, and the energies and forces that the surface
    /// received.
    fn soft_bend_rows(temperatures: &[f64], bend_integral: bool) -> (Vec<RateRecord>, u64) {
        let settings = format!("route = \"uniform\"\nbend_integral = {bend_integral}");
        let (report, [geometries, _]) = soft_bend_report(temperatures, &settings);
        (report.results, geometries)
    }

    /// The report on the soft bend with `settings`, and the geometries and
    /// products that the surface received.
    fn soft_bend_report(temperatures: &[f64], settings: &str) -> (WorkflowReport, [u64; 2]) {
        soft_bend_report_from(&SoftBend::geometry(), temperatures, settings)
    }

    /// The same with `geometry` as the content of the file.
    fn soft_bend_report_from(
        geometry: &Geometry,
        temperatures: &[f64],
        settings: &str,
    ) -> (WorkflowReport, [u64; 2]) {
        report_on(&mut SoftBend, geometry, temperatures, settings)
    }

    fn report_on<P: Pes + Send>(
        surface: &mut P,
        geometry: &Geometry,
        temperatures: &[f64],
        settings: &str,
    ) -> (WorkflowReport, [u64; 2]) {
        let mut report = execute(&proton("uniform"), WorkflowCommand::Rate).expect("report");
        report.results.clear();
        let config: WorkflowConfig = toml::from_str(&format!(
            r#"
                temperatures = {temperatures:?}
                {settings}
                [system]
                name = "soft bend"
                molecule = true
                [pes]
                kind = "cbe"
                library = "not opened"
            "#
        ))
        .expect("config");
        let mut pes = CallTally::new(surface);
        let x = &geometry.coordinates_bohr;
        let saddle = pes.evaluate(x, 1, x.len(), 0).energy[0];
        run_generic(
            &config,
            WorkflowCommand::Rate,
            geometry,
            saddle,
            &mut pes,
            &mut report,
        );
        (report, [pes.geometries, pes.products])
    }

    /// A light atom that goes through a heavy triangle's axis, `s` along it and `r` away
    /// from it. A bend makes the barrier thinner, and the bend itself stiffens at first
    /// along the path and softens further out:
    ///
    /// ```text
    /// V = ½kr² + D/cosh²(as[1 + cr²/(1 + r²)]) + 0.15 kr² tanh²(2as)/cosh²(2as),
    /// ```
    ///
    /// with 40 kJ/mol for `D`, a bend of 200 cm⁻¹, a crossover at 150 K and `cD = 0.7k`.
    /// The strong bends can make it thinner still, by `py/(1 + y)` in the bracket with `√y`
    /// for the energy `½kr²` over the thermal one at 200 K.
    #[derive(Clone, Copy)]
    struct ThinnedByBend {
        /// `cD/k`
        soft: f64,
        /// `p`
        strong: f64,
    }

    const THINNED: ThinnedByBend = ThinnedByBend {
        soft: 0.7,
        strong: 0.0,
    };

    impl ThinnedByBend {
        const HEIGHT: f64 = 40.0 / 2625.4996;
        const MASS: f64 = 1822.888486209;
        const SIDE: f64 = 4.0;

        /// `[a, k, c]`.
        fn shape(self) -> [f64; 3] {
            let a = 2.0
                * std::f64::consts::PI
                * KB_DEFAULT
                * 150.0
                * (Self::MASS / (2.0 * Self::HEIGHT)).sqrt();
            let k = Self::MASS * (200.0 / 219_474.631_363_2_f64).powi(2);
            [a, k, self.soft * k / Self::HEIGHT]
        }

        fn geometry() -> Geometry {
            let out = Self::SIDE / 3.0_f64.sqrt();
            let coordinates_bohr = vec![
                out,
                0.0,
                0.0,
                -0.5 * out,
                2.0,
                0.0,
                -0.5 * out,
                -2.0,
                0.0,
                0.0,
                0.0,
                2.5,
            ];
            let masses = [1.0e5, 1.0e5, 1.0e5, 1.0];
            Geometry {
                symbols: ["Xe", "Xe", "Xe", "H"].map(String::from).to_vec(),
                coordinates_bohr,
                masses_au: masses.iter().flat_map(|m| [m * Self::MASS; 3]).collect(),
                cell_angstrom: [0.0; 9],
                periodic_axes: [false; 3],
                fixed: vec![false; 12],
            }
        }

        /// The energy, and its derivatives by `s` and by `r²`.
        fn model(self, s: f64, u: f64) -> [f64; 3] {
            let [a, k, c] = self.shape();
            let over = k / (2.0 * KB_DEFAULT * 200.0);
            let y = (over * u).powi(2);
            let thinner = 1.0 + c * u / (1.0 + u) + self.strong * y / (1.0 + y);
            let thins =
                c / (1.0 + u).powi(2) + self.strong * 2.0 * over * over * u / (1.0 + y).powi(2);
            let tanh = (a * s * thinner).tanh();
            let barrier = Self::HEIGHT * (1.0 - tanh * tanh);
            let fall = -2.0 * a * tanh * barrier;
            let near = (2.0 * a * s).tanh();
            let square = near * near;
            let stiffer = 0.15 * k * square * (1.0 - square);
            let rise = 0.6 * k * a * near * (1.0 - square) * (1.0 - 2.0 * square);
            [
                0.5 * k * u + barrier + stiffer * u,
                fall * thinner + rise * u,
                0.5 * k + stiffer + fall * s * thins,
            ]
        }

        fn at(self, x: &[f64]) -> (f64, Vec<f64>) {
            let atom = |i: usize| [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
            let minus = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|k| a[k] - b[k]);
            let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
            let cross = |a: [f64; 3], b: [f64; 3]| {
                [0, 1, 2].map(|k: usize| {
                    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                    a[i] * b[j] - a[j] * b[i]
                })
            };
            let heavy = [atom(0), atom(1), atom(2)];
            let normal = cross(minus(heavy[1], heavy[0]), minus(heavy[2], heavy[0]));
            let area = dot(normal, normal).sqrt();
            let normal = normal.map(|v| v / area);
            let centre = [0, 1, 2].map(|k| heavy.iter().map(|p| p[k]).sum::<f64>() / 3.0);
            let from = minus(atom(3), centre);
            let height = dot(from, normal);
            let off = [0, 1, 2].map(|k| from[k] - height * normal[k]);
            let [mut energy, along, across] = self.model(height - 2.5, dot(off, off));
            let pull = [0, 1, 2].map(|k| along * normal[k] + 2.0 * across * off[k]);
            // The plane of the triangle turns with it.
            let turn = (along - 2.0 * height * across) / area;
            let mut gradient = vec![0.0; 12];
            for i in 0..3 {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                let side = minus(heavy[j], heavy[k]);
                let turned = cross(side, off);
                let length = dot(side, side).sqrt();
                let stretch = length - Self::SIDE;
                energy += 1.0e4 * stretch * stretch;
                for a in 0..3 {
                    gradient[3 * i + a] += turn * turned[a] - pull[a] / 3.0;
                    let spring = 2.0e4 * stretch * side[a] / length;
                    gradient[3 * j + a] += spring;
                    gradient[3 * k + a] -= spring;
                }
            }
            gradient[9..].copy_from_slice(&pull);
            (energy, gradient)
        }
    }

    impl Pes for ThinnedByBend {
        fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let (energy, gradients): (Vec<_>, Vec<_>) =
                xs.chunks_exact(n_dof).map(|x| self.at(x)).unzip();
            PesDeriv {
                energy,
                gradient: (deriv > 0).then(|| gradients.concat()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let step = 2.0e-3 / v.iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut out = vec![0.0; x.len()];
            for (at, weight) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
                let moved: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + at * step * v).collect();
                for (out, g) in out.iter_mut().zip(self.at(&moved).1) {
                    *out += weight * g / (12.0 * step);
                }
            }
            Ok(out)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The strong bends of a barrier that they make thinner are below their own crossover
    /// where the straight molecule is above its own. The exact rates are those of the
    /// states of `s` and the bend together, from a separate program: coupled channels on
    /// a grid, with every energy above the lowest state of the reactants.
    #[test]
    fn a_barrier_that_a_bend_makes_thinner_has_its_exact_rate() {
        let geometry = ThinnedByBend::geometry();
        let exact = [(200.0, 1.1193), (222.0, 0.8773), (300.0, 0.4520)];
        let temperatures = exact.map(|(kelvin, _)| kelvin);
        let (report, _) = report_on(&mut { THINNED }, &geometry, &temperatures, "");
        for (row, (kelvin, exact)) in report.results.iter().zip(exact) {
            let best = row.recommended.as_ref().expect("a rate");
            assert_eq!(best.formula, Formula::UniformBendIntegrated, "{kelvin} K");
            let miss = (best.ln_kappa - exact).abs();
            assert!(miss < 0.1, "{kelvin} K: {} {exact}", best.ln_kappa);
            let bar = best.bar.expect("a bar");
            assert!(miss < bar && bar < 0.3, "{kelvin} K: {miss} {bar}");
        }
    }

    /// A barrier that only strong bends make much thinner. The bend stays as stiff as it is
    /// along the orbits, so nothing else tells. The exact rates are from the program of
    /// [`a_barrier_that_a_bend_makes_thinner_has_its_exact_rate`].
    #[test]
    fn strong_bends_change_the_rate_or_its_bar() {
        let geometry = ThinnedByBend::geometry();
        let mut barrier = ThinnedByBend {
            soft: 0.2,
            strong: 0.4,
        };
        let exact = [(155.0, 3.2230), (200.0, 1.6189)];
        let temperatures = exact.map(|(kelvin, _)| kelvin);
        for settings in ["", "bend_integral = false"] {
            let (report, _) = report_on(&mut barrier, &geometry, &temperatures, settings);
            for (row, (kelvin, exact)) in report.results.iter().zip(exact) {
                let best = row.recommended.as_ref().expect("a rate");
                let bar = best.bar.expect("a bar");
                let miss = (best.ln_kappa - exact).abs();
                assert!(miss < bar, "{settings} {kelvin} K: {miss} {bar}");
                let strong = row.strong_bends.as_ref().expect("an estimate");
                let left_out = strong.left_out.expect("a size");
                assert!(left_out > 0.4, "{kelvin} K: {left_out}");
                if settings.is_empty() {
                    assert_eq!(best.formula, Formula::UniformBendIntegrated);
                    assert_eq!(row.status, "ok");
                    assert_eq!(strong.in_bar, None);
                    assert!(miss < 0.15 && bar < 0.5, "{kelvin} K: {miss} {bar}");
                } else {
                    assert_eq!(best.formula, Formula::Uniform);
                    assert_eq!(strong.in_bar, Some(left_out));
                    assert!(best.reason.contains("Strong bends"), "{}", best.reason);
                }
            }
        }
    }

    /// The straight molecule keeps its rate where a strong bend does what a harmonic one
    /// does.
    #[test]
    fn a_bend_without_strong_effects_keeps_its_rate() {
        let geometry = ThinnedByBend::geometry();
        let mut barrier = ThinnedByBend {
            soft: 0.1,
            strong: 0.0,
        };
        let (report, _) = report_on(&mut barrier, &geometry, &[155.0, 200.0], "");
        for row in &report.results {
            let best = row.recommended.as_ref().expect("a rate");
            assert_eq!((row.status, best.formula), ("ok", Formula::Uniform));
            let strong = row.strong_bends.as_ref().expect("an estimate");
            assert_eq!((strong.in_bar, &strong.refusal), (Some(0.0), &None));
            let left_out = strong.left_out.expect("a size");
            assert!(left_out.abs() < 0.05, "{left_out}");
        }
    }

    /// [`SoftBend`] with lengths and energies in other units. The harmonic saddle
    /// stays, and every order of the anharmonicity takes a factor `SCALE²`.
    struct Shrunk<const TENTHS: u32>;

    impl<const TENTHS: u32> Shrunk<TENTHS> {
        const SCALE: f64 = TENTHS as f64 / 10.0;
    }

    impl<const TENTHS: u32> Pes for Shrunk<TENTHS> {
        fn evaluate(&mut self, xs: &[f64], n: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let xs: Vec<f64> = xs.iter().map(|x| Self::SCALE * x).collect();
            let mut out = SoftBend.evaluate(&xs, n, n_dof, deriv);
            (out.energy.iter_mut()).for_each(|energy| *energy /= Self::SCALE.powi(2));
            for value in out.gradient.iter_mut().flatten() {
                *value /= Self::SCALE;
            }
            out
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let x: Vec<f64> = x.iter().map(|x| Self::SCALE * x).collect();
            SoftBend.product(&x, v)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    #[test]
    fn the_first_order_of_the_bend_at_the_saddle_is_that_of_its_integral() {
        fn at<const TENTHS: u32>(beta: f64) -> [f64; 2] {
            let mut pes = Shrunk::<TENTHS>;
            let geometry = SoftBend::geometry();
            let scale = Shrunk::<TENTHS>::SCALE;
            let x: Vec<f64> = (geometry.coordinates_bohr.iter())
                .map(|x| x / scale)
                .collect();
            let system = ColdSystem {
                masses: &geometry.masses_au,
                x_ts: &x,
                e_ts: pes.evaluate(&x, 1, 18, 0).energy[0],
                molecule: true,
                periodic: false,
            };
            let rest = crate::bend::shift_at_rest(&mut pes, &system, beta).expect("shift");
            let (first, bar, _) =
                crate::bend::first_order_at_rest(&mut pes, &system, beta, Some(&rest.pair))
                    .expect("first order");
            assert!(bar < 0.02 * first.abs(), "{first} {bar}");
            [rest.shift, first].map(|value| value / scale.powi(2))
        }
        for temperature in [300.0, 400.0] {
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let [_, whole] = at::<10>(beta);
            let [half, half_first] = at::<4>(beta);
            let [small, small_first] = at::<2>(beta);
            for first in [half_first, small_first] {
                assert!((first / whole - 1.0).abs() < 0.02, "{first} {whole}");
            }
            // What is left of the integral is of the next order, four times smaller.
            let [far, near] = [half, small].map(|value| value - whole);
            assert!(near.abs() < 0.1 * whole.abs(), "{small} {whole}");
            assert!((far / near - 4.0).abs() < 1.0, "{far} {near}");
        }
    }

    /// The bend is integrated next to the orbit with `bend_integral = true`, and
    /// after the uniform rates of all rows without it.
    #[test]
    fn both_bend_integrals_start_from_the_saddle_of_the_surface() {
        let exact = SoftBend::geometry();
        let mut file = exact.clone();
        for x in &mut file.coordinates_bohr {
            *x = (*x / ANGSTROM_TO_BOHR * 1.0e3).round() / 1.0e3 * ANGSTROM_TO_BOHR;
        }
        let run = |geometry: &Geometry, settings: &str| {
            let (report, _) = soft_bend_report_from(geometry, &[160.0], settings);
            let row = &report.results[0];
            let best = row.recommended.as_ref().expect("rate");
            assert_eq!(best.formula, Formula::UniformBendIntegrated);
            let bend = row.bend.as_ref().expect("bend");
            let values = [
                bend.integrated.ln_kappa.expect("integrated"),
                bend.gaussian.ln_kappa.expect("gaussian"),
                best.ln_kappa,
            ];
            (values, report.saddle.is_some())
        };
        for settings in ["", "bend_integral = true"] {
            let (expected, moved) = run(&exact, settings);
            assert!(!moved);
            let (found, moved) = run(&file, settings);
            assert!(moved, "three decimals miss the saddle");
            for (found, expected) in found.iter().zip(expected) {
                assert!(
                    (found - expected).abs() < 1.0e-6,
                    "{settings}: {found} {expected}"
                );
            }
        }
    }

    /// The bend keeps 0.49 of its curvature on the orbit at 1.36 times the crossover, so
    /// it is held straight at all three temperatures. The crossover lies between 200 K
    /// and 300 K. The colder two rows have their integral along the orbit.
    #[test]
    fn the_bend_is_integrated_where_the_recommended_rate_uses_it() {
        let temperatures = [160.0, 200.0, 300.0];
        let (full, _) = soft_bend_report(&temperatures, "bend_integral = true");
        let (used, received) = soft_bend_report(&temperatures, "");
        let value = |row: &RateRecord| {
            let best = row.recommended.clone().expect("rate");
            (best.formula, best.ln_kappa, best.bar)
        };
        for (row, full) in used.results.iter().zip(&full.results) {
            let (found, whole) = (value(row), value(full));
            let same = (found.0, found.1) == (whole.0, whole.1);
            assert!(same, "{} K: {found:?} {whole:?}", row.temperature_k);
            // The other pairs are estimated on two solutions for the orbit.
            let [found, whole] = [found.2, whole.2].map(|bar| bar.expect("a bar"));
            assert!((found - whole).abs() < 1.0e-5, "{} K", row.temperature_k);
            assert_eq!(value(row).0, Formula::UniformBendIntegrated);
            // The higher side is a well, and the input names no reactants.
            let of_well = |warning: &String| warning.contains("that side is a well");
            assert!(row.warning.iter().all(of_well), "{:?}", row.warning);
            assert_eq!(row.bend.is_some(), row.temperature_k < 250.0);
            let own = row.uniform.as_ref().and_then(|rate| rate.ln_kappa);
            let shift = row.bend_estimate.as_ref().and_then(|bend| bend.shift);
            let moved = own
                .zip(shift)
                .map(|(own, shift)| own + shift)
                .expect("both");
            assert!((value(row).1 - moved).abs() < 1.0e-12);
        }
        let [soft, uniform, hot] = &used.results[..] else {
            panic!("three rows");
        };
        // Both sides of the barrier count above the crossover without a colder row too.
        let (alone, _) = soft_bend_report(&temperatures[2..], "");
        let level = |row: &RateRecord| {
            let level = row.reactant_level.as_ref().expect("the higher side");
            [level.level_hartree, level.shift.unwrap_or(0.0)]
        };
        let [alone, hot_level] = [&alone.results[0], hot].map(|row| {
            let (_, ln_kappa, bar) = value(row);
            [level(row), [ln_kappa, bar.expect("a bar")]].concat()
        });
        for (alone, beside_colder) in alone.iter().zip(&hot_level) {
            assert!((alone - beside_colder).abs() < 1.0e-6, "{alone}");
        }
        // The harmonic bend on the orbits, each moved by its integral, gives nearly the
        // same rate. The plain rate is 8.973 and 4.230 at the colder two.
        for (row, harmonic) in [(soft, 7.4286), (uniform, 3.3530), (hot, 0.7008)] {
            let (_, ln_kappa, bar) = value(row);
            assert!((ln_kappa - harmonic).abs() < 0.04, "{ln_kappa} {harmonic}");
            assert!(bar.expect("a bar") > 0.1);
        }
        // Far below the crossover nothing is left beside the integral along the orbit.
        let along = &soft.bend.as_ref().expect("bend").integrated;
        let beyond = value(soft).1 - along.ln_kappa.expect("integrated");
        assert!(beyond.abs() < 5.0e-3, "{beyond}");
        // The path shows both sides, and the higher one is a well. Only the reactants,
        // which this input does not name, tell whether anything is bound in it. The sign
        // of the unstable mode, which is arbitrary, decides which end comes first.
        for row in [soft, uniform] {
            let mut ends = (row.resonance.as_ref())
                .and_then(|check| check.ends)
                .expect("both sides");
            ends.sort_by(|a, b| a.level_hartree.total_cmp(&b.level_hartree));
            let [lower, higher] = ends;
            assert!(higher.well && higher.level_hartree > lower.level_hartree);
            let warning = row.warning.as_ref().expect("a well on the higher side");
            assert!(warning.contains("that side is a well"), "{warning}");
            assert!(!warning.contains("was not looked at"), "{warning}");
        }

        // Without the integral the row says that it is missing.
        let (off, _) = soft_bend_report(&temperatures[1..2], "bend_integral = false");
        assert_eq!(value(&off.results[0]).0, Formula::Uniform);
        let warning = off.results[0].warning.as_ref().expect("no integral");
        assert!(warning.contains("bend_integral = true"), "{warning}");
        // A separate program gave -0.5782 at 300 K for the integral over the potential of
        // the bend at the saddle alone.
        let geometry = SoftBend::geometry();
        let system = ColdSystem {
            masses: &geometry.masses_au,
            x_ts: &geometry.coordinates_bohr,
            e_ts: SoftBend::at(&geometry.coordinates_bohr).0,
            molecule: true,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * 300.0);
        let rest = crate::bend::shift_at_rest(&mut SoftBend, &system, beta).expect("a shift");
        let (shift, error) = (rest.shift, rest.error);
        assert!(
            (shift + 0.5782).abs() < 5.0e-4 && error < 1.0e-3,
            "{shift} {error}"
        );

        let shared = used.crossover.expect("crossover").evaluations;
        let totals = used.results.iter().filter_map(|row| row.total_evaluations);
        let [mut forces, mut hvps] = [shared.forces, shared.hvps];
        for total in totals {
            assert_eq!(
                total.gradient_equivalents,
                Some(total.forces + 2 * total.hvps)
            );
            forces += total.forces;
            hvps += total.hvps;
        }
        // No row counts the energy at the saddle, the gradient that shows that
        // geometry to be stationary, nor the two Hessians of the refusal at 300 K.
        assert_eq!([forces + 2, hvps + 24], received);
    }

    fn system_of<'a>(geometry: &'a Geometry, x_ts: &'a [f64]) -> ColdSystem<'a> {
        ColdSystem {
            masses: &geometry.masses_au,
            x_ts,
            e_ts: SoftBend::at(x_ts).0,
            molecule: true,
            periodic: false,
        }
    }

    fn orbit_of_soft_bend(system: &ColdSystem<'_>, beta: f64) -> Orbit {
        let mut found = None;
        crate::cold::cold_ln_kappa_with_orbit(
            &mut SoftBend,
            system,
            beta,
            ColdOptions::default(),
            |coeff, k_count, map| {
                found = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )
        .expect("a rate");
        found.expect("an orbit")
    }

    /// Cartesian coordinates or coefficients of atoms, turned by `about` around
    /// the axis `(1, 2, 3)`.
    fn turned(x: &[f64], about: f64) -> Vec<f64> {
        let axis = [1.0, 2.0, 3.0].map(|a: f64| a / 14.0_f64.sqrt());
        let (s, c) = about.sin_cos();
        x.chunks_exact(3)
            .flat_map(|p| {
                let along: f64 = p.iter().zip(&axis).map(|(p, a)| p * a).sum();
                std::array::from_fn::<_, 3, _>(|i| {
                    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                    let across = axis[j] * p[k] - axis[k] * p[j];
                    c * p[i] + s * across + (1.0 - c) * along * axis[i]
                })
            })
            .collect()
    }

    fn estimate_of(
        system: &ColdSystem<'_>,
        beta: f64,
        orbit: &Orbit,
        saddle: &mut Option<Vec<f64>>,
    ) -> Result<(f64, f64), SiError> {
        let found =
            crate::bend::estimated_shifts(&mut SoftBend, system, beta, orbit, saddle, true)?;
        let chosen = crate::bend::softest_candidate(&found);
        found.into_iter().nth(chosen).expect("a pair").shift
    }

    #[test]
    fn the_estimate_gives_up_on_a_bend_about_to_split() {
        let geometry = SoftBend::geometry();
        let system = system_of(&geometry, &geometry.coordinates_bohr);
        let beta = 1.0 / (KB_DEFAULT * 220.0);
        let orbit = orbit_of_soft_bend(&system, beta);
        let mut saddle = None;
        let mut estimate = |beta| estimate_of(&system, beta, &orbit, &mut saddle);
        let (measured, _) = estimate(beta).expect("an estimate");
        assert!(measured < -0.3);
        // The second one takes the saddle of the first.
        assert!((estimate(beta).expect("an estimate").0 - measured).abs() < 1.0e-8);
        // The ring of a colder orbit is unstable or lost.
        assert!(estimate(beta * 220.0 / 120.0).is_err());
    }

    /// The axes of the bend plane do not turn with the molecule, so each of these
    /// looks along another direction.
    #[test]
    fn the_estimate_is_the_same_however_the_molecule_lies_and_holds_its_error() {
        let geometry = SoftBend::geometry();
        let kelvin = 220.0;
        let beta = 1.0 / (KB_DEFAULT * kelvin);
        let system = system_of(&geometry, &geometry.coordinates_bohr);
        let orbit = orbit_of_soft_bend(&system, beta);
        let estimates = [0.0, 0.7, 1.9, 2.6].map(|about| {
            let x_ts = turned(&geometry.coordinates_bohr, about);
            let orbit = Orbit::new(
                &turned(&orbit.coeff, about),
                orbit.k_count,
                orbit.map.clone(),
            );
            let system = system_of(&geometry, &x_ts);
            estimate_of(&system, beta, &orbit, &mut None).expect("an estimate")
        });
        let (first, _) = estimates[0];
        let rate = crate::bend_integrated_rate(
            &mut SoftBend,
            &system,
            kelvin,
            &crate::BendSettings::default(),
        )
        .expect("an integral");
        let integral = rate.log_kappa - rate.gaussian.log_kappa;
        for (shift, error) in estimates {
            assert!((shift - first).abs() < 5.0e-4, "{shift} {first}");
            assert!(
                (shift - integral).abs() < error,
                "{shift} {error} {integral}"
            );
        }
    }

    #[test]
    fn a_saddle_is_measured_once() {
        let geometry = SoftBend::geometry();
        let system = ColdSystem {
            masses: &geometry.masses_au,
            x_ts: &geometry.coordinates_bohr,
            e_ts: SoftBend::at(&geometry.coordinates_bohr).0,
            molecule: true,
            periodic: false,
        };
        let mut known = None;
        let mut saddle = || {
            crate::uniform_rate::known_saddle(&mut SoftBend, &system, &mut known).expect("a saddle")
        };
        let (measured, again) = (saddle(), saddle());
        assert!(measured.products > 0 && again.products == 0);
        let sorted = |modes: &crate::cbe::SaddleModes| {
            let mut values = modes.values.clone();
            values.sort_by(f64::total_cmp);
            values
        };
        let (first, second) = (sorted(&measured), sorted(&again));
        assert_eq!(first.len(), second.len());
        let largest = first.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (a, b) in first.iter().zip(&second) {
            assert!((a - b).abs() < 1.0e-10 * largest, "{a} {b}");
        }
        let overlap: f64 = measured
            .mode
            .iter()
            .zip(&again.mode)
            .map(|(a, b)| a * b)
            .sum();
        assert!((overlap.abs() - 1.0).abs() < 1.0e-9, "{overlap}");
    }

    #[test]
    fn a_bend_integrated_first_row_counts_the_energy_at_the_saddle() {
        let (refused, attempt) = soft_bend_rows(&[120.0], false);
        assert_eq!(
            refused[0].refusal.as_ref().expect("refusal").kind,
            "morse-index"
        );
        let (rows, received) = soft_bend_rows(&[120.0], true);
        assert_eq!(rows[0].formula, Some(RateFormula::BendIntegrated));
        let bend = rows[0].bend.as_ref().expect("bend");
        let resonance = rows[0].resonance.as_ref().expect("check");
        // `attempt` has the energy at the saddle, the search for the saddle and
        // the calls of the straight orbit. No row counts the last two.
        assert_eq!(
            rows[0].evaluations.forces + bend.evaluations.forces + resonance.evaluations.forces,
            received - (attempt - 1)
        );
        let (both, _) = soft_bend_rows(&[120.0, 200.0], true);
        assert_eq!(both[0].evaluations.forces, rows[0].evaluations.forces);
        let (alone, _) = soft_bend_rows(&[200.0], false);
        assert_eq!(both[1].evaluations.forces, alone[0].evaluations.forces - 1);
    }
}
