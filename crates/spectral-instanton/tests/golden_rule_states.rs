//! The `golden-rule` command for diabatic states from a file.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Value};

const SHIPPED: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/examples/config/golden-rule-two-states.toml"
);

fn golden_rule(config: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(config)
        .args(arguments)
        .output()
        .expect("run spectral-instanton")
}

fn report(output: &Output) -> Value {
    let errors = String::from_utf8_lossy(&output.stderr);
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {errors}"))
}

fn number(row: &Value, key: &str) -> f64 {
    row[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key} is {}", row[key]))
}

/// The states `a` and `b` with a coupling, in a folder of their own.
fn states(name: &str, file: &Value, masses: &[f64], temperatures: &[f64]) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("golden-states-{name}"));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("states.json"), file.to_string()).unwrap();
    let config = folder.join("config.toml");
    let text = format!(
        "schema_version = 1\ntemperatures = {temperatures:?}\n[system]\nname = \"{name}\"\n\
         [model]\nkind = \"diabatic\"\nmasses_amu = {masses:?}\n\
         [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
         reactant = \"a\"\nproduct = \"b\"\n"
    );
    std::fs::write(&config, text).unwrap();
    config
}

/// `coefficient x^power` in one coordinate.
fn term(coefficient: f64, name: &str, power: i32) -> Value {
    json!({"coefficient": coefficient, "powers": {name: power}})
}

fn constant(coefficient: f64) -> Value {
    json!({ "coefficient": coefficient })
}

struct Model {
    coordinates: Value,
    reactant: Vec<Value>,
    product: Vec<Value>,
    coupling: Vec<Value>,
    minima: Value,
    crossings: Value,
}

impl Model {
    /// The shipped well and line.
    fn shipped() -> Self {
        Self {
            coordinates: json!(["x"]),
            reactant: vec![term(0.17, "x", 2), term(-0.17, "x", 3), term(0.1, "x", 4)],
            product: vec![constant(0.0575), term(-0.06, "x", 1)],
            coupling: vec![constant(2e-4), term(2e-4, "x", 1)],
            minima: json!([[0.1]]),
            crossings: json!([[0.45]]),
        }
    }

    fn file(&self) -> Value {
        json!({
            "coordinates": self.coordinates,
            "states": [
                {"name": "b", "energy_hartree": self.product},
                {"name": "a", "energy_hartree": self.reactant, "minima_bohr": self.minima},
            ],
            "couplings": [{
                "between": ["b", "a"],
                "energy_hartree": self.coupling,
                "crossings_bohr": self.crossings,
            }],
        })
    }

    fn run(&self, name: &str, masses: &[f64], temperatures: &[f64]) -> Value {
        let output = golden_rule(&states(name, &self.file(), masses, temperatures), &[]);
        report(&output)
    }
}

/// The exact rates are those of a sinc grid and the Airy function of scipy.
#[test]
fn the_shipped_states_have_a_rate_close_to_the_exact_one() {
    let output = golden_rule(Path::new(SHIPPED), &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["model"], "diabatic");
    let crossing = &report["states"]["crossings"][0];
    assert!((number(crossing, "height_kcal_mol") - 17.2565).abs() < 1e-3);
    assert!((number(crossing, "coupling_cm1") - 65.8424).abs() < 1e-3);
    for row in report["results"].as_array().unwrap() {
        assert_eq!(row["status"], "ok", "{row}");
        let ratio = number(row, "rate_per_s") / number(row, "exact_rate_per_s");
        assert!((ratio - 1.0).abs() < 0.02, "{row}");
        assert!(number(row, "ln_rate_error") < 1e-8, "{row}");
        assert!(row["refusal"].is_null() && row["exact_refusal"].is_null());
        assert_eq!(row["paths"].as_array().unwrap().len(), 1);
    }
    for (mass, temperature, exact) in [
        (1.007_825_03, 600.0, 7.778_315_86e7),
        (1.007_825_03, 300.0, 5.635_413_92e7),
        (2.014_101_78, 300.0, 6.304_927_79e5),
    ] {
        let name = format!("scipy-{mass}-{temperature}");
        let report = Model::shipped().run(&name, &[mass], &[temperature]);
        let got = number(&report["results"][0], "exact_rate_per_s");
        assert!((got / exact - 1.0).abs() < 1e-6, "{name}: {got}");
    }
}

/// Model A of Ye et al. (2025) with a product of its own.
fn beside_barrier(product: Vec<Value>) -> Model {
    Model {
        coordinates: json!(["x"]),
        reactant: vec![
            constant(0.05),
            term(0.005, "x", 1),
            term(-0.02, "x", 2),
            term(0.0025, "x", 4),
        ],
        product,
        coupling: vec![constant(4e-4)],
        minima: json!([[-2.0], [2.0]]),
        crossings: json!([[0.4]]),
    }
}

const BARRIER_MASS: f64 = 1.007_192_7;

fn temperature(beta: f64) -> f64 {
    315_775.024_804 / beta
}

fn log10_ratio_to_exact(row: &Value) -> f64 {
    (number(row, "rate_per_s") / number(row, "exact_rate_per_s")).log10()
}

/// The numbers are exact golden-rule rates of the model of the paper, from a separate calculation.
#[test]
fn the_shipped_crossing_next_to_a_barrier_has_a_rate_close_to_the_exact_one() {
    let path = Path::new(SHIPPED).with_file_name("golden-rule-beside-barrier.toml");
    let output = golden_rule(&path, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    let other = report["states"]["other_wells"].as_array().unwrap();
    assert_eq!(other.len(), 1);
    // The well next to the crossing is the higher one.
    assert!(number(&other[0], "height_kcal_mol") > 5.0);
    for (row, (reference, side)) in (report["results"].as_array().unwrap())
        .iter()
        .zip([(-2.77, 1.0), (-11.87, -1.0)])
    {
        let got = number(row, "rate_per_s").log10();
        assert!((got - reference).abs() < 0.05, "{row}");
        assert!(log10_ratio_to_exact(row).abs() < 0.03, "{row}");
        assert!(row["product_time_fraction"].is_null());
        let paths = row["paths"].as_array().unwrap();
        assert_eq!(paths.len(), 2, "{row}");
        let largest = (paths.iter())
            .max_by(|a, b| number(a, "rate_per_s").total_cmp(&number(b, "rate_per_s")))
            .unwrap();
        let minimum = largest["minimum_bohr"][0].as_f64().unwrap();
        assert!(minimum * side > 0.0, "{row}");
    }
}

/// The product of model B falls towards the barrier.
#[test]
fn both_products_next_to_a_barrier_agree_with_the_exact_rate() {
    let away = vec![constant(0.08), term(-0.08, "x", 1)];
    let towards = vec![constant(0.02), term(0.08, "x", 1)];
    for (name, product, betas) in [
        ("barrier-a", away, [300.0, 800.0]),
        ("barrier-b", towards, [600.0, 2500.0]),
    ] {
        let model = beside_barrier(product);
        let report = model.run(name, &[BARRIER_MASS], &betas.map(temperature));
        for row in report["results"].as_array().unwrap() {
            assert_eq!(row["status"], "ok", "{row}");
            assert!(log10_ratio_to_exact(row).abs() < 0.03, "{row}");
        }
    }
}

#[test]
fn a_well_without_a_path_adds_nothing_unless_it_is_the_only_one() {
    let mut model = beside_barrier(vec![constant(0.08), term(-0.08, "x", 1)]);
    let both = model.run("barrier-no-path", &[BARRIER_MASS], &[temperature(800.0)]);
    let row = &both["results"][0];
    let paths = row["paths"].as_array().unwrap();
    assert_eq!(paths.len(), 2, "{row}");
    assert_eq!(paths[0]["refusal"]["kind"], "no-path");
    assert_eq!(row["rate_per_s"], paths[1]["rate_per_s"]);
    model.minima = json!([[-2.0]]);
    let config = states(
        "barrier-far-well",
        &model.file(),
        &[BARRIER_MASS],
        &[temperature(800.0)],
    );
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(3));
    let row = &report(&output)["results"][0];
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("no well has a path"), "{reason}");
}

/// The wall of the product bends the hop as the barrier does. The leading rate is 4.6 times
/// too small for the first product.
#[test]
fn an_inverted_crossing_with_a_steep_wall_stays_refused() {
    let from = |x0: f64, parts: [f64; 4]| {
        // `parts` are the coefficients in powers of `x - x0`.
        let [a, b, c, d] = parts;
        vec![
            constant(a - b * x0 + c * x0 * x0 - d * x0.powi(3)),
            term(b - 2.0 * c * x0 + 3.0 * d * x0 * x0, "x", 1),
            term(c - 3.0 * d * x0, "x", 2),
            term(d, "x", 3),
        ]
    };
    let barrier = beside_barrier(from(
        0.387_632_103_539_7,
        [0.048_989_431_7, -0.08, 0.08, -0.05],
    ));
    let mut well = beside_barrier(vec![constant(-0.02), term(0.02, "x", 1), term(0.6, "x", 3)]);
    well.reactant = vec![term(0.05, "x", 2)];
    well.minima = json!([[0.0]]);
    well.crossings = json!([[0.3]]);
    for (name, model, beta) in [
        ("wall-barrier", barrier, 450.0),
        ("wall-well", well, 1000.0),
    ] {
        let report = model.run(name, &[BARRIER_MASS], &[temperature(beta)]);
        let row = &report["results"][0];
        assert_eq!(row["status"], "refused", "{row}");
        assert_eq!(row["refusal"]["kind"], "numerical-refusal", "{row}");
    }
}

const WAVENUMBER: f64 = 4.556_335e-6;

/// The model of Ansari et al., Nat. Commun. 15, 4335 (2024). Its first mode has 1000 cm^-1 and
/// carries the reaction. The others have 240 cm^-1 on the reactant and `spectators` on the
/// product.
fn spectators(name: &str, spectators: &[f64]) -> Value {
    const MASS: f64 = 8.0;
    let half = |wavenumber: f64| 0.5 * MASS * 1822.888_486 * (wavenumber * WAVENUMBER).powi(2);
    let (stiff, shift, energy) = (half(1000.0), -0.08 * 1.889_726_1, 0.0345);
    let names = &["x", "y", "z"][..=spectators.len()];
    let mut reactant = vec![term(stiff, "x", 2)];
    let mut product = vec![
        constant(stiff * shift * shift - energy),
        term(-2.0 * stiff * shift, "x", 1),
        term(stiff, "x", 2),
    ];
    for (name, wavenumber) in names[1..].iter().zip(spectators) {
        reactant.push(term(half(240.0), name, 2));
        product.push(term(half(*wavenumber), name, 2));
    }
    let mut crossing = vec![0.0; names.len()];
    crossing[0] = (shift * shift - energy / stiff) / (2.0 * shift);
    let model = Model {
        coordinates: json!(names),
        reactant,
        product,
        coupling: vec![constant(1e-5)],
        minima: json!([vec![0.0; names.len()]]),
        crossings: json!([crossing]),
    };
    let report = model.run(name, &vec![MASS; names.len()], &[300.0]);
    report["results"][0].clone()
}

/// The exact rates are integrals of the correlation function of the harmonic modes over real
/// time.
#[test]
fn a_rate_next_to_a_branch_point_is_close_to_the_exact_one() {
    for (name, modes, exact, passed) in [
        ("branch-near", &[380.0][..], 5.0069e4, false),
        ("branch-at", &[393.0][..], 6.1837e4, false),
        ("branch-just-passed", &[394.0][..], 6.2952e4, true),
        ("branch-passed", &[600.0][..], 7.16e6, true),
        ("branch-two", &[480.0, 420.0][..], 1.066e6, true),
    ] {
        let row = spectators(name, modes);
        assert_eq!(row["status"], "ok", "{row}");
        assert!(row["warning"].is_null(), "{row}");
        assert!(number(&row, "ln_rate_error") < 1e-2, "{row}");
        assert!(
            (number(&row, "rate_per_s") / exact - 1.0).abs() < 0.1,
            "{row}"
        );
        let branch = &row["paths"][0]["branch_point"];
        assert_eq!(branch["passed"], passed, "{row}");
        assert_eq!(branch["rate_over_leading"].is_null(), passed, "{row}");
    }
}

#[test]
fn a_rate_far_from_a_branch_point_is_the_leading_one() {
    let row = spectators("branch-far", &[300.0]);
    assert_eq!(row["status"], "ok", "{row}");
    assert!(row["paths"][0].get("branch_point").is_none(), "{row}");
    // The rate of version 0.16.0, which has no branch points.
    assert!((number(&row, "rate_per_s") / 26_047.662_099_283_23 - 1.0).abs() < 1e-9);
}

#[test]
fn the_shipped_model_behind_a_branch_point_has_a_rate_close_to_the_exact_one() {
    let path = Path::new(SHIPPED).with_file_name("golden-rule-branch-point.toml");
    let output = golden_rule(&path, &[]);
    assert_eq!(output.status.code(), Some(0));
    let row = &report(&output)["results"][0];
    assert!(
        (number(row, "rate_per_s") / 5.53e5 - 1.0).abs() < 0.1,
        "{row}"
    );
}

/// The soft mode moves the hop along the path. The action then has a pole at the branch point,
/// and `Theta` as a straight line gives 0.43 times the exact rate.
#[test]
fn a_branch_point_with_a_tilted_soft_mode_has_a_rate_close_to_the_exact_one() {
    let mixed = json!({"coefficient": 0.070_511_483_1, "powers": {"x": 1, "y": 1}});
    let model = Model {
        coordinates: json!(["x", "y"]),
        reactant: vec![term(0.173_221_567, "x", 2), term(0.016_239_777_3, "y", 2)],
        product: vec![
            constant(-0.056_297_310_5),
            term(0.163_843_553, "x", 1),
            term(0.289_306_197, "x", 2),
            mixed,
            term(-0.017_892_811_6, "y", 1),
            term(0.136_713_477, "y", 2),
        ],
        coupling: vec![constant(1e-5)],
        minima: json!([[0.0, 0.0]]),
        crossings: json!([[0.047_266_7, -0.575_587_7]]),
    };
    let report = model.run("branch-tilted", &[8.0, 8.0], &[300.0]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    assert!(
        (number(row, "rate_per_s") / 1.254_6e7 - 1.0).abs() < 0.05,
        "{row}"
    );
}

/// Two wells with a path of the higher one that disappears near `beta = 680`.
fn merging_wells() -> Model {
    let mut model = beside_barrier(vec![constant(0.08), term(-0.08, "x", 1)]);
    model.reactant[1] = term(0.013, "x", 1);
    model
}

fn sum_of_paths(row: &Value) -> f64 {
    let paths = row["paths"].as_array().unwrap().iter();
    paths.filter_map(|path| path["rate_per_s"].as_f64()).sum()
}

fn warns_of_merging_paths(row: &Value) -> bool {
    (row["warning"].as_str()).is_some_and(|warning| warning.contains("paths merge"))
}

/// The sums over the paths are 2.17 and 0.54 times the exact rate on the two sides.
#[test]
fn paths_that_merge_next_to_a_barrier_have_a_warning_and_the_rate_of_the_integral() {
    let betas = [650.0, 760.0, 300.0, 1500.0].map(temperature);
    let report = merging_wells().run("barrier-merging", &[BARRIER_MASS], &betas);
    let rows = report["results"].as_array().unwrap();
    for (row, leading) in rows.iter().zip([2.17, 0.54]) {
        assert_eq!(row["status"], "approximate", "{row}");
        assert!(warns_of_merging_paths(row), "{row}");
        let exact = number(row, "exact_rate_per_s");
        let paths = sum_of_paths(row);
        assert!((paths / exact - leading).abs() < 0.01, "{row}");
        assert!(
            (number(row, "rate_per_s") / exact - 1.0).abs() < 0.05,
            "{row}"
        );
        let ratio = number(row, "integral_over_leading");
        assert!((number(row, "rate_per_s") / paths / ratio - 1.0).abs() < 1e-9);
    }
    for row in &rows[2..] {
        assert_eq!(row["status"], "ok", "{row}");
        assert!(!warns_of_merging_paths(row), "{row}");
        assert!((number(row, "rate_per_s") / sum_of_paths(row) - 1.0).abs() < 1e-9);
    }
}

/// The lines are then not the paths, so the rate stays that of the paths.
#[test]
fn paths_that_merge_in_two_coordinates_have_a_warning_only() {
    let mut model = merging_wells();
    model.coordinates = json!(["x", "y"]);
    model.reactant.push(term(0.1, "y", 2));
    model.product.push(term(0.1, "y", 2));
    model.minima = json!([[-2.0, 0.0], [2.0, 0.0]]);
    model.crossings = json!([[0.35, 0.0]]);
    let betas = [650.0, 1500.0].map(temperature);
    let report = model.run("barrier-merging-two", &[BARRIER_MASS, 2.0], &betas);
    let [merging, far] = [0, 1].map(|row| &report["results"][row]);
    assert_eq!(merging["status"], "approximate", "{merging}");
    assert!(warns_of_merging_paths(merging), "{merging}");
    assert!(number(merging, "integral_over_leading") < 0.6);
    assert_eq!(far["status"], "ok", "{far}");
    assert!(far["warning"].is_null(), "{far}");
    for row in [merging, far] {
        assert!((number(row, "rate_per_s") / sum_of_paths(row) - 1.0).abs() < 1e-9);
    }
}

/// For a light particle the rate of the integral is also 1.18 times the exact one.
#[test]
fn paths_that_merge_and_a_rate_far_from_the_exact_one_are_both_in_the_warning() {
    let report = merging_wells().run("barrier-merging-light", &[0.2], &[temperature(335.0)]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "approximate", "{row}");
    assert!(warns_of_merging_paths(row), "{row}");
    let warning = row["warning"].as_str().unwrap();
    let exact = "; the instanton rate is 1.18 times the exact golden-rule rate of this model";
    assert!(warning.ends_with(exact), "{warning}");
}

/// The start of the search is then no longer the exact path.
#[test]
fn a_crossing_next_to_a_barrier_has_a_rate_in_two_coordinates() {
    let product = || vec![constant(0.08), term(-0.08, "x", 1)];
    let own = beside_barrier(product()).run("barrier-one", &[BARRIER_MASS], &[temperature(1000.0)]);
    let mut two = beside_barrier(product());
    two.coordinates = json!(["x", "y"]);
    two.reactant.push(term(0.1, "y", 2));
    two.product.push(term(0.1, "y", 2));
    two.minima = json!([[-2.0, 0.1], [2.0, -0.1]]);
    two.crossings = json!([[0.4, 0.05]]);
    let masses = [BARRIER_MASS, 2.0];
    let same = two.run("barrier-two", &masses, &[temperature(1000.0)]);
    let [own, same] = [&own, &same].map(|report| number(&report["results"][0], "ln_rate"));
    assert!((own - same).abs() < 1e-9, "{own} {same}");
    two.reactant
        .push(json!({"coefficient": 0.02, "powers": {"x": 1, "y": 1}}));
    two.minima = json!([[-2.0, 0.2], [2.0, -0.2]]);
    let coupled = two.run("barrier-coupled", &masses, &[temperature(1000.0)]);
    let row = &coupled["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    assert!(row["paths"].as_array().unwrap().len() == 2, "{row}");
}

/// Next to a barrier `Theta` changes along the path too, and that is no branch point. A second
/// coordinate that is much stiffer on the product has one.
#[test]
fn a_branch_point_next_to_a_barrier_has_a_warning() {
    for (product, near) in [(0.02, false), (0.05, true)] {
        let mut model = beside_barrier(vec![constant(0.08), term(-0.08, "x", 1)]);
        model.coordinates = json!(["x", "y"]);
        model.reactant.push(term(0.02, "y", 2));
        model.product.push(term(product, "y", 2));
        model.minima = json!([[-2.0, 0.0], [2.0, 0.0]]);
        model.crossings = json!([[0.4, 0.0]]);
        let report = model.run(
            &format!("barrier-branch-{near}"),
            &[BARRIER_MASS, 2.0],
            &[temperature(1000.0)],
        );
        let row = &report["results"][0];
        let warning = row["warning"].as_str().unwrap_or_default();
        assert_eq!(warning.contains("branch point"), near, "{row}");
        assert_eq!(row["status"] == "ok", !near, "{row}");
    }
}

/// Another vibration that is the same in both states takes no part.
#[test]
fn a_second_coordinate_that_does_not_change_leaves_the_rate() {
    let one = Model::shipped();
    let own = one.run("one-coordinate", &[12.0], &[600.0, 300.0]);
    let mut two = Model::shipped();
    two.coordinates = json!(["x", "y"]);
    two.reactant.push(term(0.1, "y", 2));
    two.product.push(term(0.1, "y", 2));
    two.minima = json!([[0.0, 0.1]]);
    two.crossings = json!([[0.5, 0.05]]);
    let both = two.run("two-coordinates", &[12.0, 1.0], &[600.0, 300.0]);
    assert_eq!(both["modes"], 2);
    for row in 0..2 {
        let (own, both) = (&own["results"][row], &both["results"][row]);
        for key in ["ln_rate", "classical_rate_per_s"] {
            assert!(
                (number(own, key) / number(both, key) - 1.0).abs() < 1e-11,
                "{key}"
            );
        }
        assert_eq!(both["exact_refusal"]["kind"], "no-exact-result");
    }
}

/// The reactant falls below its minimum behind the barrier, and the crossing is there.
#[test]
fn a_path_below_the_minimum_of_the_reactant_is_refused() {
    let (crossing, slope) = (0.99, 0.03);
    let height = 0.1 * f64::powi(crossing, 2) - 0.1 * f64::powi(crossing, 3);
    let model = Model {
        coordinates: json!(["x", "y"]),
        reactant: vec![term(0.1, "x", 2), term(-0.1, "x", 3), term(0.1, "y", 2)],
        product: vec![
            constant(height - slope * crossing),
            term(slope, "x", 1),
            term(0.1, "y", 2),
        ],
        coupling: vec![constant(2e-4)],
        minima: json!([[0.0, 0.0]]),
        crossings: json!([[crossing, 0.0]]),
    };
    let betas = [280.0, 350.0].map(temperature);
    let report = model.run("below-minimum", &[BARRIER_MASS, 2.0], &betas);
    let [barely, below] = [0, 1].map(|row| &report["results"][row]);
    assert!(number(barely, "rate_per_s") > 0.0, "{barely}");
    let warning = barely["warning"].as_str().unwrap();
    assert!(warning.contains("below the minimum"), "{warning}");
    assert_eq!(below["status"], "refused", "{below}");
    assert!(below["rate_per_s"].is_null() && below["action"].is_null());
    assert_eq!(below["refusal"]["kind"], "below-minimum", "{below}");
    assert_eq!(below["paths"][0]["refusal"]["kind"], "below-minimum");
}

/// The time on a product well that lies higher than the reactant grows without a limit towards its
/// bottom. The energy of a cold path is so close to it that no step of the search is there.
#[test]
fn a_cold_path_just_above_a_higher_product_has_a_rate() {
    let (crossing, distance) = (2.4, 4.0);
    let well = |shift: f64, energy: f64| {
        vec![
            constant(energy + 0.5 * shift * shift),
            term(-shift, "x", 1),
            term(0.5, "x", 2),
        ]
    };
    let energy = 0.5 * f64::powi(crossing, 2) - 0.5 * f64::powi(crossing - distance, 2);
    let model = Model {
        coordinates: json!(["x"]),
        reactant: well(0.0, 0.0),
        product: well(distance, energy),
        coupling: vec![constant(1e-4)],
        minima: json!([[0.0]]),
        crossings: json!([[crossing]]),
    };
    let betas = [7.0, 9.0, 11.0];
    let report = model.run(
        "cold-product",
        &[1.0 / 1_822.888_486_209],
        &betas.map(temperature),
    );
    // Two equal parabolas have the path in closed form.
    let shift = 0.5 * distance * distance;
    for (row, beta) in report["results"].as_array().unwrap().iter().zip(betas) {
        let half = 0.5 * beta;
        let past_half = (energy / shift * half.sinh()).asinh();
        let time = half + past_half;
        let action = energy * time + shift * (half.cosh() - past_half.cosh()) / half.sinh();
        let share = number(row, "product_time_fraction") - time / beta;
        assert!(share.abs() < 1e-5, "{row}");
        assert!((number(row, "action") / action - 1.0).abs() < 1e-5, "{row}");
    }
}

#[test]
fn the_rate_is_the_sum_over_the_crossings() {
    let mut model = Model::shipped();
    model.reactant = vec![term(0.1, "x", 2)];
    model.product = vec![constant(0.06), term(-0.04, "x", 2)];
    model.coupling = vec![constant(2e-4)];
    let one = model.run("one-crossing", &[12.0], &[600.0]);
    model.crossings = json!([[0.6], [-0.6]]);
    let two = model.run("two-crossings", &[12.0], &[600.0]);
    let (one, two) = (&one["results"][0], &two["results"][0]);
    for key in ["rate_per_s", "classical_rate_per_s"] {
        assert!(
            (number(two, key) / number(one, key) - 2.0).abs() < 1e-12,
            "{key}"
        );
    }
    assert!(number(one, "action") > 0.0 && two["action"].is_null());
    let paths = two["paths"].as_array().unwrap();
    let parts: f64 = paths.iter().map(|path| number(path, "rate_per_s")).sum();
    assert!((parts / number(two, "rate_per_s") - 1.0).abs() < 1e-12);
    // The product falls on both sides.
    let reason = two["exact_refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("closed on one side"), "{reason}");
}

/// The product is on the same side of the crossing as the reactant.
#[test]
fn an_inverted_crossing_has_a_negative_time_on_the_product() {
    let mut model = Model::shipped();
    model.reactant = vec![term(0.17, "x", 2)];
    model.product = vec![constant(-0.03), term(0.18, "x", 1)];
    model.coupling = vec![constant(2e-4)];
    model.crossings = json!([[0.2]]);
    let report = model.run("inverted", &[1.008], &[1000.0, 300.0, 100.0]);
    for row in report["results"].as_array().unwrap() {
        assert_eq!(row["status"], "ok", "{row}");
        assert!(number(row, "product_time_fraction") < 0.0);
        let ratio = number(row, "rate_per_s") / number(row, "exact_rate_per_s");
        assert!((ratio - 1.08).abs() < 0.01, "{row}");
    }
}

/// Rounding leaves a coupling of 1e-26 at the hop, which is no rate.
#[test]
fn a_coupling_that_vanishes_at_the_crossing_is_refused() {
    let mut model = Model::shipped();
    model.coordinates = json!(["x", "y"]);
    model.reactant = vec![term(0.1, "x", 2), term(0.1, "y", 2)];
    model.product = vec![constant(0.06), term(-0.04, "x", 1), term(0.1, "y", 2)];
    model.coupling = vec![term(1e-3, "y", 1)];
    model.minima = json!([[0.0, 0.0]]);
    model.crossings = json!([[0.6, 0.1]]);
    let config = states("vanishing", &model.file(), &[12.0, 1.0], &[600.0]);
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(3));
    let row = &report(&output)["results"][0];
    assert!(row["rate_per_s"].is_null(), "{row}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("over the width of the reactant"),
        "{reason}"
    );
}

#[test]
fn a_file_that_cannot_be_used_exits_two_and_says_why() {
    let good = Model::shipped().file();
    let change = |pointer: &str, value: Value| {
        let mut file = good.clone();
        *file.pointer_mut(pointer).unwrap() = value;
        file
    };
    let crossings = "/couplings/0/crossings_bohr";
    let third = json!({"name": "c", "energy_hartree": []});
    for (name, file, message) in [
        (
            "no-name",
            change("/states/1/name", json!("c")),
            "no state with the name `a`",
        ),
        (
            "same-name",
            change("/states/1/name", json!("b")),
            "same name",
        ),
        (
            "three-states",
            change(
                "/states",
                json!([good["states"][0], good["states"][1], third]),
            ),
            "rate is that of two states",
        ),
        (
            "unknown-coordinate",
            change("/states/0/energy_hartree/1/powers", json!({"z": 1})),
            "which is no coordinate",
        ),
        (
            "negative-power",
            change("/states/0/energy_hartree/1/powers/x", json!(-1)),
            "power -1",
        ),
        (
            "no-minimum",
            change("/states/1/minima_bohr", json!([])),
            "`minima_bohr`",
        ),
        (
            "wide-minimum",
            change("/states/1/minima_bohr", json!([[0.0, 0.0]])),
            "1 finite coordinates",
        ),
        (
            "one-minimum-twice",
            change("/states/1/minima_bohr", json!([[0.0], [0.05]])),
            "lead to the one minimum",
        ),
        (
            "no-crossing",
            change(crossings, json!([])),
            "`crossings_bohr`",
        ),
        (
            "one-crossing-twice",
            change(crossings, json!([[0.45], [0.55]])),
            "lead to the one crossing",
        ),
        (
            "no-coupling",
            change("/couplings/0/between", json!(["a", "c"])),
            "one coupling between them",
        ),
        (
            "never-crossing",
            change(
                "/states/0/energy_hartree",
                json!([constant(-1.0), term(-0.1, "x", 4)]),
            ),
            "leads to no lowest crossing",
        ),
        (
            "unknown-key",
            change("/couplings/0", json!({"width": 1.0})),
            "unknown field",
        ),
    ] {
        let output = golden_rule(&states(name, &file, &[12.0], &[300.0]), &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(errors.contains(message), "{name}: {errors}");
    }
    let output = golden_rule(&states("masses", &good, &[1.0, 1.0], &[300.0]), &[]);
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(
        errors.contains("mass for each of the 1 coordinates"),
        "{errors}"
    );
    let shipped = std::fs::read_to_string(SHIPPED).unwrap().replace(
        "../../testdata/",
        concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/"),
    );
    // Temperatures beside the energies do not make them possible.
    for (name, scales) in [
        ("energies", "energies_kcal_mol = [5.0]"),
        ("both", "temperatures = [600.0]\nenergies_kcal_mol = [5.0]"),
    ] {
        let config = shipped.replace("temperatures = [600.0, 300.0]", scales);
        assert_ne!(config, shipped);
        let path =
            Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("golden-states-{name}.toml"));
        std::fs::write(&path, config).unwrap();
        let output = golden_rule(&path, &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains("temperatures only"), "{name}: {message}");
    }
}

/// The product is 300 times as stiff as the reactant, whose vibration alone would allow the
/// temperature. A path with short elements at the hop needs gigabytes of memory there.
#[test]
fn a_temperature_too_low_for_the_product_is_an_error_that_names_it() {
    let (stiffness, bottom) = (0.17 * 9e4, 0.5 + 0.5 / 300.0);
    let model = Model {
        reactant: vec![term(0.17, "x", 2)],
        product: vec![
            constant(stiffness * bottom * bottom),
            term(-2.0 * stiffness * bottom, "x", 1),
            term(stiffness, "x", 2),
        ],
        crossings: json!([[0.5]]),
        ..Model::shipped()
    };
    let output = golden_rule(
        &states("stiff-product", &model.file(), &[12.0], &[0.1]),
        &[],
    );
    let errors = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{errors}");
    assert!(errors.contains("temperatures has 1e-1 K"), "{errors}");
    let hot = model.run("stiff-product-hot", &[12.0], &[300.0]);
    assert_eq!(hot["results"][0]["status"], "ok", "{hot}");
}

/// The second well needs 0.12 K. For the first well and the crossing 0.08 K is enough.
#[test]
fn a_temperature_too_low_for_another_well_is_an_error_that_names_it() {
    let model = Model {
        coordinates: json!(["x"]),
        reactant: vec![
            constant(0.0683),
            term(0.024, "x", 1),
            term(-0.0352, "x", 2),
            term(-0.038 / 3.0, "x", 3),
            term(0.0044, "x", 4),
            term(0.0016, "x", 5),
        ],
        product: vec![constant(0.116), term(-0.08, "x", 1)],
        coupling: vec![constant(4e-4)],
        minima: json!([[-2.0], [2.0]]),
        crossings: json!([[0.6]]),
    };
    let output = golden_rule(
        &states("stiff-well", &model.file(), &[BARRIER_MASS], &[0.1]),
        &[],
    );
    let errors = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{errors}");
    assert!(errors.contains("temperatures has 1e-1 K"), "{errors}");
    let warm = model.run("stiff-well-warm", &[BARRIER_MASS], &[0.13]);
    assert_ne!(warm["results"][0]["status"], "refused", "{warm}");
}
