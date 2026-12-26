use super::super::{crossover, run_generic_monitored, OutputFormat, RateRecord, SurfaceSnapshot};
use super::*;

/// A surface of the distances of three or four atoms, with its Hessian
/// products from central differences of the exact gradient.
struct Distances {
    leps: bool,
}

impl Distances {
    /// Energy and its slope along each distance.
    fn value(&self, r: &[f64]) -> (f64, Vec<f64>) {
        if !self.leps {
            let (depth, size) = (0.01, 3.0_f64);
            let mut energy = 0.0;
            let slopes = r
                .iter()
                .map(|r| {
                    let six = (size / r).powi(6);
                    energy += 4.0 * depth * (six * six - six);
                    -24.0 * depth * (2.0 * six * six - six) / r
                })
                .collect();
            return (energy, slopes);
        }
        let (depth, steep, r0, sato) = (0.1745, 1.03, 1.4, 0.14);
        let mut coulomb = [[0.0; 2]; 3];
        let mut exchange = [[0.0; 2]; 3];
        for (i, r) in r.iter().enumerate() {
            let e = (-steep * (r - r0)).exp();
            let slope = -steep * e;
            let singlet = [e * e - 2.0 * e, 2.0 * (e - 1.0) * slope]
                .map(|value| depth * value * (1.0 + sato));
            let triplet = [e * e + 2.0 * e, 2.0 * (e + 1.0) * slope]
                .map(|value| 0.5 * depth * value * (1.0 - sato));
            for order in 0..2 {
                coulomb[i][order] = 0.5 * (singlet[order] + triplet[order]);
                exchange[i][order] = 0.5 * (singlet[order] - triplet[order]);
            }
        }
        let [a, b, c] = exchange.map(|value| value[0]);
        let root = (0.5 * ((a - b).powi(2) + (b - c).powi(2) + (a - c).powi(2))).sqrt();
        let total: f64 = coulomb.iter().map(|value| value[0]).sum();
        let slopes = (0..3)
            .map(|i| {
                let others = a + b + c - exchange[i][0];
                let of_root = 0.5 * (2.0 * exchange[i][0] - others) / root * exchange[i][1];
                (coulomb[i][1] - of_root) / (1.0 + sato)
            })
            .collect();
        ((total - root) / (1.0 + sato), slopes)
    }

    fn gradient(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let atoms = x.len() / 3;
        let pairs: Vec<(usize, usize)> = (0..atoms)
            .flat_map(|i| (i + 1..atoms).map(move |j| (i, j)))
            .collect();
        let r: Vec<f64> = pairs
            .iter()
            .map(|(i, j)| {
                (0..3)
                    .map(|k| (x[3 * i + k] - x[3 * j + k]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let (energy, slopes) = self.value(&r);
        let mut gradient = vec![0.0; x.len()];
        for ((i, j), (slope, r)) in pairs.iter().zip(slopes.iter().zip(&r)) {
            for k in 0..3 {
                let along = slope * (x[3 * i + k] - x[3 * j + k]) / r;
                gradient[3 * i + k] += along;
                gradient[3 * j + k] -= along;
            }
        }
        (energy, gradient)
    }
}

impl Pes for Distances {
    fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, _: u8) -> PesDeriv {
        let (energy, gradients): (Vec<_>, Vec<_>) =
            xs.chunks(n_dof).map(|x| self.gradient(x)).unzip();
        PesDeriv {
            energy,
            gradient: Some(gradients.concat()),
            hessian: None,
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let step = 1.0e-4 / v.iter().map(|value| value * value).sum::<f64>().sqrt();
        let at = |factor: f64| {
            let moved: Vec<f64> = x
                .iter()
                .zip(v)
                .map(|(x, v)| x + factor * step * v)
                .collect();
            self.gradient(&moved).1
        };
        let [near, back, far, far_back] = [at(1.0), at(-1.0), at(2.0), at(-2.0)];
        Ok((0..x.len())
            .map(|i| (8.0 * (near[i] - back[i]) - (far[i] - far_back[i])) / (12.0 * step))
            .collect())
    }
}

/// From `scripts/rate_constant_mpmath.py`: `ln k` at 300 and 200 K.
const LEPS: [(f64, f64); 2] = [
    (300.0, -36.771_966_060_490_365),
    (200.0, -43.672_026_568_303_14),
];
const FOUR_ATOMS: [(f64, f64); 2] = [
    (300.0, 22.997_449_440_634_327),
    (200.0, 18.737_278_996_574_556),
];

fn leps_geometry() -> Geometry {
    let r = 1.753_465_606_301_226_9;
    Geometry {
        symbols: vec!["H".to_string(); 3],
        coordinates_bohr: vec![0.0, 0.0, 0.0, 0.0, 0.0, r, 0.0, 0.0, 2.0 * r],
        masses_au: vec![1.007_825_03 * AMU; 9],
        cell_angstrom: [0.0; 9],
        periodic_axes: [false; 3],
        fixed: vec![false; 9],
    }
}

fn leps_config(extra: &str, reactants: &str) -> WorkflowConfig {
    toml::from_str(&format!(
        r#"
        temperatures = [250.0, 200.0]
        [system]
        name = "H + H2"
        geometry = "h3.xyz"
        molecule = true
        [pes]
        kind = "rgpot"
        engine = "engine.so"
        config = "engine.capnp"
        [rate_constant]
        {extra}
        {reactants}
        "#
    ))
    .expect("test configuration")
}

const ATOM_AND_DIATOMIC: &str = r#"
        [[rate_constant.reactants]]
        name = "H"
        atoms = [0]
        electronic_degeneracy = 2
        [[rate_constant.reactants]]
        name = "H2"
        atoms = [1, 2]
        symmetry_number = 2
        electronic_degeneracy = 1
"#;
const SADDLE_NUMBERS: &str = "saddle_symmetry_number = 1\n saddle_electronic_degeneracy = 2";

fn close(found: f64, reference: f64, bar: f64) {
    assert!(
        (found - reference).abs() <= 2.0e-8 + bar,
        "{found:.15}, reference {reference:.15}, bar {bar:.1e}"
    );
}

#[test]
fn an_atom_and_a_diatomic_give_the_reference_rate_constant() {
    let geometry = leps_geometry();
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let settings = config.rate_constant.as_ref().unwrap();
    settings.validate(&config, Some(&geometry)).unwrap();
    let mut pes = Distances { leps: true };
    let energy = pes.gradient(&geometry.coordinates_bohr).0;
    let reaction = Reaction::solve(settings, &geometry, energy, &mut pes).unwrap();
    for (temperature, reference) in LEPS {
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let k = reaction.rate_constants("cm3/s", beta, 1.5, 1.0e-3).unwrap();
        close(k.harmonic_tst.ln_value, reference, k.harmonic_tst.bar);
        assert_eq!(k.instanton.ln_value, k.harmonic_tst.ln_value + 1.5);
        assert!(k.instanton.bar >= 1.0e-3 && k.instanton.bar < 1.1e-3);
        for k in [k.harmonic_tst, k.instanton] {
            assert!(k.lower < k.value && k.value < k.upper);
        }
    }
    let summary = &reaction.summary;
    close(summary.barrier_hartree, 0.014_634_395_411_765_84, 0.0);
    assert!(summary.assumed.is_empty());
    assert!(summary.left_out.contains(&UNREPORTED_PRODUCTS.to_string()));
    assert_eq!(summary.reactants[1].frequencies_cm1.len(), 1);
}

#[test]
fn one_reactant_gives_the_reference_rate_constant_per_second() {
    let (a, b) = (1.687_200_094_604_476_8, 2.906_477_649_196_757_5);
    let geometry = Geometry {
        symbols: vec!["He".to_string(); 4],
        coordinates_bohr: vec![a, 0.0, 0.0, -a, 0.0, 0.0, 0.0, b, 0.0, 0.0, -b, 0.0],
        masses_au: vec![4.0 * AMU; 12],
        cell_angstrom: [0.0; 9],
        periodic_axes: [false; 3],
        fixed: vec![false; 12],
    };
    let directory =
        std::env::temp_dir().join(format!("spectral-instanton-well-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let write = |name: &str, x: [f64; 12]| {
        let rows: String = x
            .chunks(3)
            .map(|x| format!("He {} {} {}\n", x[0], x[1], x[2]))
            .collect();
        let path = directory.join(name);
        std::fs::write(&path, format!("4\n\n{rows}")).unwrap();
        path
    };
    let well = write(
        "well.xyz",
        [
            0.7, 0.6, 0.6, 0.6, -0.6, -0.7, -0.6, 0.6, -0.6, -0.6, -0.65, 0.6,
        ],
    );
    let mut settings = RateConstantConfig {
        saddle_symmetry_number: Some(4.0),
        saddle_electronic_degeneracy: None,
        separation_angstrom: None,
        reactants: vec![ReactantConfig {
            name: "cluster".to_string(),
            atoms: vec![0, 1, 2, 3],
            geometry: Some(well),
            symmetry_number: Some(12.0),
            electronic_degeneracy: None,
        }],
    };
    assert_eq!(settings.unit(), "1/s");
    let mut pes = Distances { leps: false };
    let energy = pes.gradient(&geometry.coordinates_bohr).0;
    let reaction = Reaction::solve(&settings, &geometry, energy, &mut pes).unwrap();
    for (temperature, reference) in FOUR_ATOMS {
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let k = reaction.rate_constants("1/s", beta, 0.0, 0.0).unwrap();
        close(k.harmonic_tst.ln_value, reference, k.harmonic_tst.bar);
    }
    assert_eq!(reaction.summary.assumed.len(), 1);
    assert!(reaction.summary.assumed[0].contains("electronic_degeneracy"));

    let at_saddle = [a, 0.0, 0.0, -a, 0.0, 0.0, 0.0, b, 0.0, 0.0, -b, 0.0];
    let at_saddle = at_saddle.map(|value| value * BOHR_TO_ANGSTROM);
    settings.reactants[0].geometry = Some(write("saddle.xyz", at_saddle));
    let error = Reaction::solve(&settings, &geometry, energy, &mut pes)
        .err()
        .expect("the saddle is no reactant")
        .to_string();
    assert!(error.contains("not a minimum"), "{error}");
    std::fs::remove_dir_all(directory).unwrap();
}

fn empty_report(config: &WorkflowConfig) -> WorkflowReport {
    WorkflowReport {
        schema_version: 1,
        command: WorkflowCommand::Rate,
        system: config.system.name.clone(),
        strictness: config.strictness,
        kb_convention: config.kb_convention,
        pes: "test".to_string(),
        hvp: None,
        geometry: None,
        saddle: None,
        provenance: super::super::Provenance {
            git_sha: String::new(),
            crate_version: String::new(),
            blas: String::new(),
            thread_policy: String::new(),
        },
        crossover: None,
        results: Vec::new(),
        rate_constant: None,
        orbit_file: None,
    }
}

fn run(config: &WorkflowConfig, command: WorkflowCommand, fail: bool) -> WorkflowReport {
    run_at(config, command, fail, leps_geometry())
}

fn run_at(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    fail: bool,
    geometry: Geometry,
) -> WorkflowReport {
    let mut pes = Distances { leps: true };
    let energy = pes.gradient(&geometry.coordinates_bohr).0;
    let mut report = empty_report(config);
    let mut calls = 0;
    run_generic_monitored(
        config,
        command,
        &geometry,
        energy,
        &mut pes,
        &mut report,
        |_| {
            calls += 1;
            // One call before the rows, and two for each: after its rate and
            // after the estimate of the step error.
            SurfaceSnapshot {
                failure: (fail && calls > 5).then(|| "the engine stopped".to_string()),
                ..SurfaceSnapshot::default()
            }
        },
        |_, _, _, _, _| Ok(Some(0.0)),
    );
    report
}

fn returned(report: &WorkflowReport) -> Vec<&RateRecord> {
    report
        .results
        .iter()
        .filter(|row| row.ln_kappa.is_some())
        .collect()
}

#[test]
fn every_returned_row_has_the_constant_of_its_recommended_ln_kappa() {
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let report = run(&config, WorkflowCommand::Rate, false);
    let rows = returned(&report);
    assert_eq!(rows.len(), 2, "{:?}", report.results);
    for row in &rows {
        let k = row.rate_constant.as_ref().expect("rate constant");
        let (ln_kappa, bar) = crossover::best(row).unwrap();
        assert_eq!(ln_kappa, row.recommended.as_ref().unwrap().ln_kappa);
        assert_eq!(k.instanton.ln_value, k.harmonic_tst.ln_value + ln_kappa);
        assert!(k.instanton.bar >= bar.unwrap());
    }

    let text = super::super::render(&report, OutputFormat::Text).unwrap();
    for part in [
        "harmonic TST k (cm³/s)",
        "instanton k (cm³/s)",
        "Left out:",
        "anharmonicity",
    ] {
        assert!(text.contains(part), "{part} is not in\n{text}");
    }
    assert!(!text.contains("Assumed") && text.contains("error of the formula"));

    let mut two_formulas = report.clone();
    for row in &mut two_formulas.results {
        row.recommended = None;
    }
    let text = super::super::render(&two_formulas, OutputFormat::Text).unwrap();
    assert!(!text.contains("formula"), "{text}");
    two_formulas.results[1].formula = Some(super::super::RateFormula::BendIntegrated);
    let text = super::super::render(&two_formulas, OutputFormat::Text).unwrap();
    let endings: Vec<&str> = (text.lines().skip(3).take(3))
        .filter_map(|line| line.split_whitespace().last())
        .collect();
    assert_eq!(
        endings,
        ["formula", "gaussian", "bend-integrated"],
        "{text}"
    );

    let table = super::super::render(&report, OutputFormat::Csv).unwrap();
    let mut reader = csv::Reader::from_reader(table.as_bytes());
    let header = reader.headers().unwrap().clone();
    let column = |name: &str| header.iter().position(|cell| cell == name).expect("column");
    for (record, row) in reader.records().zip(&rows) {
        let record = record.unwrap();
        let k = row.rate_constant.as_ref().unwrap().instanton;
        assert_eq!(
            record[column("k_instanton")].parse::<f64>().unwrap(),
            k.value
        );
        assert_eq!(
            record[column("ln_k_instanton_bar")].parse::<f64>().unwrap(),
            k.bar
        );
        assert_eq!(&record[column("rate_constant_unit")], "cm3/s");
    }

    let orbit = run(&config, WorkflowCommand::Orbit, false);
    assert!(orbit.rate_constant.is_none() && orbit.results[0].rate_constant.is_none());
}

#[test]
fn a_surface_failure_at_the_reactants_keeps_ln_kappa() {
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let report = run(&config, WorkflowCommand::Rate, true);
    let rows = returned(&report);
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|row| row.rate_constant.is_none()));
    let block = report.rate_constant.as_ref().unwrap();
    assert!(block.reaction.is_none());
    assert!(block
        .refusal
        .as_ref()
        .unwrap()
        .contains("the engine stopped"));
    let text = super::super::render(&report, OutputFormat::Text).unwrap();
    assert!(
        text.contains("No rate constant: the engine stopped"),
        "{text}"
    );
}

#[test]
fn numbers_that_are_not_given_are_named() {
    let bare = r#"
        [[rate_constant.reactants]]
        name = "H"
        atoms = [0]
        [[rate_constant.reactants]]
        name = "H2"
        atoms = [1, 2]
    "#;
    let config = leps_config("", bare);
    let factors = config.rate_constant.as_ref().unwrap().factors().unwrap();
    assert_eq!(factors.assumed.len(), 2);
    assert_eq!(factors.symmetry, [1.0; 3]);
    assert_eq!(factors.electronic, [1.0; 3]);
}

#[test]
fn a_reaction_that_is_not_defined_is_refused() {
    let refusal = |extra: &str, reactants: &str| {
        let config = leps_config(extra, reactants);
        config
            .rate_constant
            .as_ref()
            .unwrap()
            .validate(&config, Some(&leps_geometry()))
            .expect_err("a refusal")
            .to_string()
    };
    let without = |line: &str| ATOM_AND_DIATOMIC.replace(line, "");
    let with = |from: &str, to: &str| ATOM_AND_DIATOMIC.replace(from, to);
    let one = "[[rate_constant.reactants]]\nname = \"H3\"\natoms = [0, 1, 2]";
    for (extra, reactants, reason) in [
        (
            SADDLE_NUMBERS,
            without("symmetry_number = 2"),
            "missing for H2",
        ),
        (
            "saddle_symmetry_number = 1",
            ATOM_AND_DIATOMIC.to_string(),
            "missing for the saddle",
        ),
        (
            SADDLE_NUMBERS,
            with("[1, 2]", "[1]"),
            "share out the atoms 0 to 2",
        ),
        (
            SADDLE_NUMBERS,
            with("[1, 2]", "[0, 1, 2]"),
            "each of them once",
        ),
        (
            SADDLE_NUMBERS,
            with("number = 2", "number = 0"),
            "must be positive",
        ),
        (
            SADDLE_NUMBERS,
            with("atoms = [0]", "atoms = [0]\nsymmetry_number = 2"),
            "is an atom",
        ),
        (
            "separation_angstrom = -1",
            ATOM_AND_DIATOMIC.to_string(),
            "positive number of angstrom",
        ),
        ("", one.to_string(), "needs a geometry"),
        (
            "",
            format!("{ATOM_AND_DIATOMIC}\n[[rate_constant.reactants]]\nname = \"X\"\natoms = []"),
            "one or two reactants, not 3",
        ),
    ] {
        let found = refusal(extra, &reactants);
        assert!(found.contains(reason), "{found}");
    }
}

#[test]
fn a_saddle_with_fixed_atoms_is_refused() {
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let mut geometry = leps_geometry();
    geometry.fixed[..3].fill(true);
    let settings = config.rate_constant.as_ref().unwrap();
    let error = settings.validate(&config, Some(&geometry)).unwrap_err();
    assert!(error.to_string().contains("free molecule"), "{error}");
}

#[test]
fn a_rate_constant_out_of_range_keeps_its_logarithm() {
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let mut report = run(&config, WorkflowCommand::Rate, false);
    let bar = 1.0e-3;
    // The last one is in range, and its upper bound is not.
    for ln_value in [-800.0, 800.0, 709.7825] {
        let k = RateConstant::new(ln_value, bar).unwrap();
        let constants = report.results[0].rate_constant.as_mut().unwrap();
        constants.instanton = k;
        let text = super::super::render(&report, OutputFormat::Text).unwrap();
        assert!(
            text.contains(&format!("exp({ln_value:.4} ± 1.0e-3)")),
            "{text}"
        );

        let json = super::super::render(&report, OutputFormat::Json).unwrap();
        let json: serde_json::Value = serde_json::from_str(&json).unwrap();
        let written = &json["results"][0]["rate_constant"]["instanton"];
        assert_eq!(written["ln_value"], ln_value);
        assert_eq!(
            written["value"].as_f64(),
            Some(k.value).filter(|k| k.is_finite())
        );
        assert_eq!(
            written["upper"].as_f64(),
            Some(k.upper).filter(|k| k.is_finite())
        );

        let table = super::super::render(&report, OutputFormat::Csv).unwrap();
        let mut reader = csv::Reader::from_reader(table.as_bytes());
        let column = (reader.headers().unwrap().iter())
            .position(|name| name == "k_instanton")
            .unwrap();
        let record = reader.records().next().unwrap().unwrap();
        assert_eq!(record[column].parse::<f64>().unwrap(), k.value);
    }
}

#[test]
fn reactants_that_do_not_fit_in_the_box_are_refused() {
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let settings = config.rate_constant.as_ref().unwrap();
    let mut geometry = leps_geometry();
    let mut pes = Distances { leps: true };
    let energy = pes.gradient(&geometry.coordinates_bohr).0;
    let mut refusal = |cell: [f64; 9]| {
        geometry.cell_angstrom = cell;
        Reaction::solve(settings, &geometry, energy, &mut pes)
            .err()
            .map(|error| error.to_string())
    };
    let skewed = |angle: f64| {
        let (sine, cosine) = angle.to_radians().sin_cos();
        [
            70.0,
            0.0,
            0.0,
            70.0 * cosine,
            70.0 * sine,
            0.0,
            0.0,
            0.0,
            70.0,
        ]
    };
    assert_eq!(refusal(skewed(90.0)), None);
    // The edges are as long, and the nearest image is 36 angstrom away.
    for cell in [skewed(30.0), skewed(90.0).map(|edge| edge * 0.35)] {
        let error = refusal(cell).expect("a refusal");
        assert!(
            error.contains("too small to set the reactants apart"),
            "{error}"
        );
    }
}

#[test]
fn a_box_that_the_surface_does_not_see_is_no_obstacle() {
    let mut config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let mut geometry = leps_geometry();
    geometry.cell_angstrom = [25.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0];
    let refusal = |config: &WorkflowConfig| {
        let report = run_at(config, WorkflowCommand::Rate, false, geometry.clone());
        report.rate_constant.expect("a rate-constant block").refusal
    };
    assert!(refusal(&config)
        .expect("an engine sees the box")
        .contains("too small"));
    config.pes = super::super::PesConfig::Cbe {
        library: PathBuf::from("libcbe.so"),
    };
    assert_eq!(refusal(&config), None);
}

/// The decimals of a file, and a molecule that lies along no axis.
#[test]
fn a_rounded_geometry_has_the_rate_of_the_saddle() {
    let mut config = leps_config("", ATOM_AND_DIATOMIC);
    config.rate_constant = None;
    let on_the_axis = run_at(&config, WorkflowCommand::Rate, false, leps_geometry());
    let along = [0.36, -0.48, 0.8];
    let mut turned = leps_geometry();
    for atom in turned.coordinates_bohr.chunks_mut(3) {
        let z = atom[2];
        atom.copy_from_slice(&along.map(|cosine| 0.3 + cosine * z));
    }
    for decimals in [10, 6, 3] {
        let mut geometry = turned.clone();
        let unit = 10.0_f64.powi(-decimals);
        for value in &mut geometry.coordinates_bohr {
            *value = (*value * BOHR_TO_ANGSTROM / unit).round() * unit / BOHR_TO_ANGSTROM;
        }
        let report = run_at(&config, WorkflowCommand::Rate, false, geometry);
        let saddle = report.saddle.expect("the file misses the saddle");
        assert!(saddle.moved_angstrom < unit, "{}", saddle.moved_angstrom);
        for (row, exact) in report.results.iter().zip(&on_the_axis.results) {
            let refusal = &row.refusal;
            let ln_kappa = row.ln_kappa.unwrap_or_else(|| panic!("{refusal:?}"));
            close(ln_kappa, exact.ln_kappa.unwrap(), 1.0e-6);
        }
    }
}

#[test]
fn a_geometry_far_from_the_saddle_is_refused() {
    let mut config = leps_config("", ATOM_AND_DIATOMIC);
    config.rate_constant = None;
    let mut geometry = leps_geometry();
    // The symmetric stretch of 0.45 angstrom, still with one unstable mode.
    geometry.coordinates_bohr[2] -= 0.85;
    geometry.coordinates_bohr[8] += 0.85;
    let report = run_at(&config, WorkflowCommand::Rate, false, geometry);
    for row in &report.results {
        let refusal = row.refusal.as_ref().expect("no saddle");
        assert_eq!(refusal.kind, "invalid-input");
        assert!(refusal.reason.contains("Optimise"), "{}", refusal.reason);
    }
}

#[test]
fn a_value_below_the_range_of_the_numbers_keeps_its_logarithm() {
    let k = RateConstant::new(-1000.0, 0.1).unwrap();
    assert_eq!(k.value, 0.0);
    assert_eq!(k.lower, 0.0);
    assert!(k.upper > 0.0);
    assert_eq!(k.ln_value, -1000.0);
    assert!(RateConstant::new(f64::NAN, 0.1).is_err());
    assert!(RateConstant::new(0.0, f64::NAN).is_err());
}

mod cbe {
    use super::*;
    use crate::cbe::{cbe_test_guard, locate_cbe_library};
    use crate::workflow::{execute, PesConfig};

    /// Table V of `doi:10.1063/1.4996339` lists the instanton rate constants;
    /// the harmonic ones are from a separate program on the same surface.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn h_ch4_has_the_published_rate_constants() {
        let _serial = cbe_test_guard();
        let example = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples/config/h-ch4-cbe-rate-constant.toml");
        let mut config = WorkflowConfig::from_path(&example).expect("example configuration");
        config.pes = PesConfig::Cbe {
            library: locate_cbe_library().expect("libcbe"),
        };
        let report = execute(&config, WorkflowCommand::Rate).expect("rate constants");
        let references = [
            (300.0, 1.90e-20, 1.8e-19),
            (250.0, 2.25e-22, 4.2e-21),
            (200.0, 2.98e-25, 5.7e-23),
        ];
        assert_eq!(report.results.len(), references.len());
        for (row, (temperature, harmonic, instanton)) in report.results.iter().zip(references) {
            assert_eq!(row.temperature_k, temperature);
            let k = row.rate_constant.as_ref().expect("rate constant");
            assert_eq!(k.unit, "cm3/s");
            assert!((k.harmonic_tst.value / harmonic - 1.0).abs() < 0.005);
            assert!((k.instanton.value / instanton - 1.0).abs() < 0.05);
        }
        let shared = report.rate_constant.as_ref().unwrap();
        let reaction = shared.reaction.as_ref().expect("reaction");
        assert!((reaction.barrier_kcal_mol - 15.01).abs() < 0.01);
        assert_eq!(reaction.symmetry_factor, 4.0);
        assert_eq!(reaction.left_out.len(), 3);
    }
}
