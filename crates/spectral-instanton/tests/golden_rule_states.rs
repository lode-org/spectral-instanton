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

/// The row with what the instanton has, also where another rate takes its place.
fn of_instanton(row: &Value) -> Value {
    let mut row = row.clone();
    if let Some(own) = row["known_rate"]["instanton"].as_object().cloned() {
        row.as_object_mut().unwrap().extend(own);
    }
    row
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

#[derive(Clone)]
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
        let away = ratio.ln().abs();
        assert!((number(row, "ln_rate_error") - away).abs() < 1e-6, "{row}");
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
fn a_well_without_a_path_adds_nothing() {
    let mut model = beside_barrier(vec![constant(0.08), term(-0.08, "x", 1)]);
    let both = model.run("barrier-no-path", &[BARRIER_MASS], &[temperature(800.0)]);
    let row = &both["results"][0];
    let paths = row["paths"].as_array().unwrap();
    assert_eq!(paths.len(), 2, "{row}");
    assert_eq!(paths[0]["refusal"]["kind"], "no-path");
    assert_eq!(row["rate_per_s"], paths[1]["rate_per_s"]);
    // The well next to the barrier counts also when the file does not have it.
    model.minima = json!([[-2.0]]);
    let far = model.run("barrier-far-well", &[BARRIER_MASS], &[temperature(800.0)]);
    let far = &far["results"][0];
    assert_eq!(far["paths"][0]["refusal"]["kind"], "no-path", "{far}");
    let ratio = number(far, "rate_per_s") / number(row, "rate_per_s");
    assert!((ratio - 1.0).abs() < 1e-6, "{far}");
}

/// The wall of the product bends the hop as the barrier does. The leading rate is 4.6 times
/// too small for the first product. That reactant has two wells and so no integral over real
/// time.
#[test]
fn an_inverted_crossing_with_a_steep_wall_has_no_narrow_error_bar() {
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
    let two_wells = barrier.run("wall-barrier", &[BARRIER_MASS], &[temperature(450.0)]);
    let row = &two_wells["results"][0];
    assert_eq!(row["status"], "refused", "{row}");
    assert_eq!(row["refusal"]["kind"], "numerical-refusal", "{row}");
    let one_well = well.run("wall-well", &[BARRIER_MASS], &[temperature(1000.0)]);
    let row = &one_well["results"][0];
    assert_eq!(row["status"], "approximate", "{row}");
    assert_eq!(row["target_met"], false, "{row}");
    assert!(row["ln_rate_error"].is_null(), "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("there is no instanton"), "{warning}");
    assert!(number(row, "rate_per_s") > 0.0, "{row}");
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
        // The rows know the integral of the quadratic states, which is this exact rate.
        let away = (number(&row, "rate_per_s") / exact).ln().abs();
        let error = number(&row, "ln_rate_error");
        assert!(away < error + 1e-3 && error < away + 0.02, "{away}: {row}");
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
    let row = of_instanton(&spectators("branch-far", &[300.0]));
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

fn only_numerical(warning: &str) -> bool {
    warning.contains("the error bar is that of the instanton equations alone")
}

fn warns_of_merging_paths(row: &Value) -> bool {
    (row["warning"].as_str()).is_some_and(|warning| warning.contains("paths merge"))
}

/// The sums over the paths are 2.22 and 0.55 times the exact rate on the two sides.
#[test]
fn paths_that_merge_next_to_a_barrier_have_a_warning_and_the_rate_of_the_integral() {
    let betas = [650.0, 760.0, 300.0, 1500.0].map(temperature);
    let report = merging_wells().run("barrier-merging", &[BARRIER_MASS], &betas);
    let rows = report["results"].as_array().unwrap();
    for (row, leading) in rows.iter().zip([2.22, 0.55]) {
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

/// Two wells with a barrier between them and one after them, behind which the state goes on
/// almost flat for a short way. The barrier between the wells is low or high.
fn two_wells_on_one_side(high: bool, crossing: f64) -> Model {
    let (reactant, wells) = if high {
        let powers = [
            0.030_326_756_068_638,
            0.018_343_244_280_134,
            -0.008_419_581_821_987,
            -0.012_926_374_162_946,
            0.003_187_997_000_558,
            0.004_087_175_641_741,
            0.000_681_195_940_290,
        ];
        (powers, json!([[-3.4], [-1.0]]))
    } else {
        let powers = [
            0.015_650_028_665_298,
            0.016_221_599_393_829,
            -0.010_591_575_428_388,
            -0.011_798_127_031_653,
            0.003_404_258_114_547,
            0.004_357_450_386_621,
            0.000_825_274_694_436,
        ];
        (powers, json!([[-2.6], [-1.2]]))
    };
    let energy = reactant.iter().rev().fold(0.0, |sum, c| sum * crossing + c);
    let parts = reactant[1..].iter().zip(1..);
    Model {
        coordinates: json!(["x"]),
        reactant: std::iter::once(constant(reactant[0]))
            .chain(parts.map(|(c, power)| term(*c, "x", power)))
            .collect(),
        product: vec![constant(energy + 0.08 * crossing), term(-0.08, "x", 1)],
        coupling: vec![constant(4e-4)],
        minima: wells,
        crossings: json!([[crossing]]),
    }
}

/// The paths of the low barrier lie above it, and those of the high barrier just below and just
/// above it. The integral counted both wells there and was 1.5 times too large.
#[test]
fn wells_without_a_barrier_between_them_count_once() {
    for (name, high, crossing, betas) in [
        ("one-side-low", false, 0.2, [1000.0, 1250.0]),
        ("one-side-high", true, 0.35, [800.0, 1000.0]),
    ] {
        let model = two_wells_on_one_side(high, crossing);
        let report = model.run(name, &[BARRIER_MASS], &betas.map(temperature));
        for row in report["results"].as_array().unwrap() {
            assert_eq!(row["status"], "ok", "{row}");
            assert!(!warns_of_merging_paths(row), "{row}");
            let ratio = number(row, "integral_over_leading");
            assert!((ratio - 1.0).abs() < 0.03, "{row}");
        }
    }
}

/// The harmonic partition function of the wells is 1.21 times too small. The rate was 1.88 times
/// the exact one with both wells above the barrier.
#[test]
fn paths_that_merge_behind_two_wells_have_the_rate_of_one_integral() {
    let model = two_wells_on_one_side(true, 0.9);
    let report = model.run("one-side-merging", &[BARRIER_MASS], &[temperature(1250.0)]);
    let row = &report["results"][0];
    assert!(warns_of_merging_paths(row), "{row}");
    let ratio = number(row, "rate_per_s") / number(row, "exact_rate_per_s");
    assert!((ratio / 1.21 - 1.0).abs() < 0.1, "{row}");
}

/// The low barrier is 1.1 `k_B T` above the higher well at 316 K and 0.5 at 789 K. The harmonic
/// partition function is 0.80 and 0.88 times the exact one there. A row with an exact rate has no
/// need of this warning.
#[test]
fn two_wells_that_a_low_barrier_hardly_separates_have_a_warning() {
    let betas = [1000.0, 400.0].map(temperature);
    let warns = |row: &Value| {
        let warning = row["warning"].as_str().unwrap_or_default();
        warning.contains("two wells of the reactant have a barrier of only")
    };
    for (high, expected) in [(false, [true, true]), (true, [false, false])] {
        let mut model = two_wells_on_one_side(high, 0.2);
        let one = model.run(&format!("near-wells-one-{high}"), &[BARRIER_MASS], &betas);
        model.coordinates = json!(["x", "y"]);
        model.reactant.push(term(0.1, "y", 2));
        model.product.push(term(0.1, "y", 2));
        let wells = model.minima.as_array().unwrap().iter();
        model.minima = wells.map(|x| json!([x[0], 0.0])).collect();
        model.crossings = json!([[0.2, 0.0]]);
        let two = model.run(
            &format!("near-wells-two-{high}"),
            &[BARRIER_MASS, 2.0],
            &betas,
        );
        for (row, expected) in expected.into_iter().enumerate() {
            let [one, two] = [&one, &two].map(|report| of_instanton(&report["results"][row]));
            assert!(!warns(&one), "{one}");
            assert_eq!(warns(&two), expected, "{two}");
        }
        // The quantum of the higher well is 3.6 to 4.6 `k_B T` at 316 K.
        let coldest = of_instanton(&two["results"][0]);
        assert_eq!(coldest["status"] == "ok", high, "{two}");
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
    let [merging, far] = [0, 1].map(|row| of_instanton(&report["results"][row]));
    assert_eq!(merging["status"], "approximate", "{merging}");
    assert!(warns_of_merging_paths(&merging), "{merging}");
    assert!(number(&merging, "integral_over_leading") < 0.6);
    assert_eq!(far["status"], "ok", "{far}");
    assert!(!warns_of_merging_paths(&far), "{far}");
    for row in [&merging, &far] {
        assert!((number(row, "rate_per_s") / sum_of_paths(row) - 1.0).abs() < 1e-9);
    }
}

/// For a light particle the rate of the integral is also 1.24 times the exact one.
#[test]
fn paths_that_merge_and_a_rate_far_from_the_exact_one_are_both_in_the_warning() {
    let report = merging_wells().run("barrier-merging-light", &[0.2], &[temperature(335.0)]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "approximate", "{row}");
    assert!(warns_of_merging_paths(row), "{row}");
    let warning = row["warning"].as_str().unwrap();
    let exact = "; the instanton rate is 1.24 times the exact golden-rule rate of this model";
    assert!(warning.contains(exact), "{warning}");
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
    let [own, same] =
        [&own, &same].map(|report| number(&of_instanton(&report["results"][0]), "ln_rate"));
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

/// Another vibration that is the same in both states takes no part. The instanton is the same, and
/// the levels of both coordinates give the exact rate of the one.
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
        let same = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 1e-11, "{both}");
        let beside = &both["known_rate"]["instanton"];
        same(number(own, "ln_rate"), number(beside, "ln_rate"));
        same(
            number(own, "classical_rate_per_s"),
            number(both, "classical_rate_per_s"),
        );
        let away = number(both, "ln_rate") - number(own, "exact_rate_per_s").ln();
        assert!(away.abs() < number(both, "ln_rate_error"), "{both}");
        assert!(number(both, "ln_rate_error") < 0.02, "{both}");
        assert_eq!(both["exact_refusal"]["kind"], "no-exact-result");
    }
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

/// The product is on the same side of the crossing as the reactant. The leading order of the
/// correlation function is exact on these surfaces.
#[test]
fn an_inverted_crossing_of_a_parabola_and_a_line_has_the_exact_rate() {
    let mut model = Model::shipped();
    model.reactant = vec![term(0.17, "x", 2)];
    model.product = vec![constant(-0.03), term(0.18, "x", 1)];
    model.coupling = vec![constant(2e-4)];
    model.crossings = json!([[0.2]]);
    let report = model.run("inverted", &[1.008], &[1000.0, 300.0, 100.0]);
    for row in report["results"].as_array().unwrap() {
        assert_eq!(row["status"], "ok", "{row}");
        let ratio = number(row, "rate_per_s") / number(row, "exact_rate_per_s");
        assert!((ratio - 1.0).abs() < 1e-3, "{row}");
        assert!(
            number(&row["time_integral"], "next_order").abs() < 1e-6,
            "{row}"
        );
        // The instanton is there to compare with.
        let path = &row["paths"][0];
        assert!(number(path, "product_time_fraction") < 0.0, "{row}");
        assert!((number(path, "rate_per_s") / number(row, "exact_rate_per_s") - 1.08).abs() < 0.01);
        assert!(row["action"].is_null() && row["product_time_fraction"].is_null());
    }
}

/// Whether `ln_rate_error` holds the exact rate.
fn holds(row: &Value, exact: f64) -> bool {
    (number(row, "rate_per_s") / exact).ln().abs() <= number(row, "ln_rate_error")
}

/// The well gets wider towards the crossing. The instanton is 0.21 times the exact rate at
/// 526 K.
fn soft_well(coordinates: &[&str]) -> Model {
    let wells = [
        0.041_179_654_363_346_97,
        0.041_862_750_486_760_83,
        0.024_091_675_561_117_003,
        0.013_779_330_315_952_2,
        0.004_679_950_509_346_295,
    ];
    let mut reactant: Vec<Value> = (2..).zip(wells).map(|(n, c)| term(c, "x", n)).collect();
    let mut product = vec![
        constant(-0.006_247_765_947_821_499),
        term(-0.020_129_786_225_802_78, "x", 1),
    ];
    let mut crossing = vec![0.0; coordinates.len()];
    crossing[0] = -1.052_306_537_629_97;
    for name in &coordinates[1..] {
        reactant.push(term(0.019_057_855_033_300_295, name, 2));
        product.push(term(0.019_057_855_033_300_295, name, 2));
    }
    Model {
        coordinates: json!(coordinates),
        reactant,
        product,
        coupling: vec![constant(4e-4)],
        minima: json!([vec![0.0; coordinates.len()]]),
        crossings: json!([crossing]),
    }
}

#[test]
fn a_soft_well_in_the_inverted_regime_has_a_rate_close_to_the_exact_one() {
    let temperatures = [1000.0, 600.0, 300.0].map(temperature);
    let line = soft_well(&["x"]).run("soft-one", &[BARRIER_MASS], &temperatures);
    let plane = soft_well(&["x", "y"]).run("soft-two", &[BARRIER_MASS; 2], &temperatures);
    let rows = |report: &Value| report["results"].as_array().unwrap().clone();
    for (one, two) in rows(&line).iter().zip(&rows(&plane)) {
        assert_eq!(two["known_rate"]["source"], "one-coordinate", "{two}");
        assert!(holds(two, number(one, "exact_rate_per_s")), "{two}");
        let two = &of_instanton(two);
        let exact = number(one, "exact_rate_per_s");
        for row in [one, two] {
            assert_eq!(row["status"], "ok", "{row}");
            assert!(
                (number(row, "rate_per_s") / exact - 1.0).abs() < 0.07,
                "{row}"
            );
            assert!(holds(row, exact), "{row}");
            assert!(number(row, "ln_rate_error") < 0.6, "{row}");
            assert!(
                number(&row["paths"][0], "rate_per_s") < 0.25 * exact,
                "{row}"
            );
        }
        // The vibration is the same on both states.
        let ratio = number(two, "rate_per_s") / number(one, "rate_per_s");
        assert!((ratio - 1.0).abs() < 1e-5, "{two}");
    }
}

/// The next order in `hbar` is large in this well, and the more so the hotter it is.
#[test]
fn a_large_next_order_makes_the_error_bar_hold_the_instanton() {
    let model = Model {
        reactant: vec![
            term(0.115_991_266_008_474_97, "x", 2),
            term(0.187_246_543_498_430_06, "x", 3),
            term(0.112_142_713_270_359_17, "x", 4),
            term(0.093_379_246_746_920_76, "x", 5),
            term(0.089_782_073_745_918_69, "x", 6),
        ],
        product: vec![
            constant(-0.284_608_439_948_536_13),
            term(-0.359_702_929_338_962_1, "x", 1),
            term(-0.004_014_426_196_683_772, "x", 2),
            term(-0.001_570_665_020_467_724_5, "x", 3),
        ],
        coupling: vec![constant(0.000_4)],
        minima: json!([[0.0]]),
        crossings: json!([[-0.851_958_914_296_554_1]]),
        ..Model::shipped()
    };
    let report = model.run("large-order", &[2.014_101_78], &[1000.0, 300.0]);
    let row = |k: usize| &report["results"][k];
    assert_eq!(row(0)["status"], "approximate");
    assert_eq!(row(0)["target_met"], false);
    let warning = row(0)["warning"].as_str().unwrap();
    assert!(warning.contains("the next order in hbar"), "{warning}");
    let instanton = number(&row(0)["paths"][0], "rate_per_s");
    let integral = number(&row(0)["time_integral"], "rate_per_s");
    let exact = number(row(0), "exact_rate_per_s");
    for held in [exact, instanton, integral] {
        assert!(holds(row(0), held), "{}", row(0));
    }
    assert_eq!(row(1)["status"], "ok", "{}", row(1));
    assert_eq!(row(1)["target_met"], true);
    assert!(
        holds(row(1), number(row(1), "exact_rate_per_s")),
        "{}",
        row(1)
    );
}

/// A line has a small next order here and gives 4.8 times the exact rate. On it the correlation
/// function is larger than at the start of the line, which is not possible.
#[test]
fn a_line_that_breaks_the_bound_of_the_correlation_function_leaves_a_wide_error_bar() {
    let model = Model {
        reactant: vec![
            term(0.232_186_629_121_300_25, "x", 2),
            term(-0.287_852_589_832_357_1, "x", 3),
            term(0.150_070_468_020_221_86, "x", 4),
            term(-0.103_474_756_976_535_49, "x", 5),
            term(0.055_021_446_269_268_64, "x", 6),
        ],
        product: vec![
            constant(-0.041_019_431_343_443_98),
            term(0.092_183_093_292_588_02, "x", 1),
            term(-0.014_824_117_949_342_555, "x", 2),
            term(0.004_500_510_582_134_011, "x", 3),
        ],
        coupling: vec![
            constant(-0.000_228_057_315_336_708_48),
            term(0.000_572_022_956_816_440_9, "x", 1),
        ],
        minima: json!([[0.0]]),
        crossings: json!([[1.097_958_233_760_622_8]]),
        ..Model::shipped()
    };
    let report = model.run("impossible-line", &[2.014_101_78], &[300.0]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "approximate", "{row}");
    assert_eq!(row["target_met"], false, "{row}");
    assert!(number(row, "ln_rate_error") >= 5.0_f64.ln(), "{row}");
    assert!(holds(row, number(row, "exact_rate_per_s")), "{row}");
    let instanton = number(&row["paths"][0], "rate_per_s");
    assert!(
        (number(row, "rate_per_s") / instanton - 1.0).abs() < 1e-12,
        "{row}"
    );
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("the rate is that of the instanton"),
        "{warning}"
    );
    assert!(!row["time_integral"]["refusal"].is_null(), "{row}");
}

/// Two groups of contours differ by a factor of 4 here, and neither is clearly the right one.
#[test]
fn contours_that_disagree_make_an_inverted_rate_approximate() {
    let model = Model {
        reactant: vec![
            term(0.385_301_728_853_083_56, "x", 2),
            term(1.660_808_052_242_603_2, "x", 3),
            term(3.988_103_833_748_712, "x", 4),
            term(4.809_481_463_475_478, "x", 5),
            term(17.075_211_999_509_012, "x", 6),
        ],
        product: vec![
            constant(-0.630_958_167_966_970_5),
            term(-2.062_740_055_032_888_7, "x", 1),
            term(-0.116_634_815_770_368_15, "x", 2),
            term(-0.119_705_822_188_892_25, "x", 3),
        ],
        coupling: vec![constant(0.000_4)],
        minima: json!([[0.0]]),
        crossings: json!([[-0.324_781_796_010_784_55]]),
        ..Model::shipped()
    };
    let report = model.run("two-groups", &[2.014_101_78], &[300.0]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "approximate", "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("its error bar is a factor of"),
        "{warning}"
    );
    assert!(
        number(&row["time_integral"], "ln_contour_difference") > 1.0,
        "{row}"
    );
    assert!(holds(row, number(row, "exact_rate_per_s")), "{row}");
}

/// The product falls slowly along `x` and vibrates along `y`, so the correlation function comes back
/// after each vibration. The curve misses that and is 265 times too large, and each instanton 250
/// times. The surfaces are quadratic, so the exact rate is known.
#[test]
fn a_product_that_falls_slowly_next_to_a_vibration_has_a_rate_close_to_the_exact_one() {
    let model = Model {
        coordinates: json!(["x", "y"]),
        reactant: vec![
            term(0.033_198_527_831_039_35, "x", 2),
            term(0.157_614_543_337_939_9, "y", 2),
        ],
        product: vec![
            constant(-0.034_841_305_026_307_16),
            term(0.008_387_385_261_958_195, "x", 1),
            term(0.435_920_307_268_943_76, "y", 2),
            term(-0.016_723_880_904_670_724, "y", 1),
        ],
        coupling: vec![constant(4e-4)],
        minima: json!([[0.0, 0.0]]),
        crossings: json!([
            [0.043_117_324_628_927_985, -0.323_529_894_213_512_64],
            [0.048_078_709_671_077, 0.383_486_500_829_014_2]
        ]),
    };
    let report = model.run("slow-product", &[BARRIER_MASS; 2], &[300.0]);
    let row = &report["results"][0];
    let exact = 2.697_173_47e8;
    assert!(
        (number(row, "rate_per_s") / exact).ln().abs() < 0.1,
        "{row}"
    );
    assert!(holds(row, exact), "{row}");
    assert!(number(row, "ln_rate_error") < 2.0_f64.ln(), "{row}");
    assert!(
        number(&row["paths"][0], "rate_per_s") > 200.0 * exact,
        "{row}"
    );
}

/// A line falls through the well at two places. The second one gives no second rate.
#[test]
fn a_crossing_behind_an_inverted_one_does_not_count_again() {
    let model = |crossings: Value| Model {
        reactant: vec![
            term(0.389_269_394_489_447_2, "x", 2),
            term(-0.683_653_660_399_093_6, "x", 3),
            term(0.710_572_360_198_231_8, "x", 4),
            term(-0.439_558_965_097_994_36, "x", 5),
            term(0.350_283_438_103_792_7, "x", 6),
        ],
        product: vec![
            constant(-0.108_611_265_743_674_32),
            term(0.343_069_958_085_117_75, "x", 1),
        ],
        coupling: vec![constant(0.000_4)],
        minima: json!([[0.0]]),
        crossings,
        ..Model::shipped()
    };
    let rows = |name: &str, crossings: Value| {
        let report = model(crossings).run(name, &[2.014_101_78], &[1000.0, 300.0]);
        report["results"].as_array().unwrap().clone()
    };
    let one = rows("one-crossing", json!([[0.423_982_782]]));
    let both = rows("crossing-behind", json!([[0.423_982_782], [0.881_853_611]]));
    for (one, both) in one.iter().zip(&both) {
        // The second crossing only changes the elements.
        for (key, change) in [("ln_rate", 0.02), ("ln_rate_error", 0.05)] {
            let own = number(one, key) - number(both, key);
            assert!(own.abs() < change, "{both}");
        }
        assert!(holds(both, number(both, "exact_rate_per_s")), "{both}");
        assert_eq!(both["paths"].as_array().unwrap().len(), 2, "{both}");
    }
}

/// The right well has the inverted crossing at the barrier and gets wider towards it. Its path is
/// 0.03 times the exact rate. The crossing at the outer wall of the left well has no path.
#[test]
fn a_well_with_an_inverted_crossing_at_the_barrier_has_its_integral() {
    let model = Model {
        reactant: vec![
            constant(0.027_203_906_769_379_657),
            term(3.578_062_158_811_666e-5, "x", 1),
            term(-0.040_186_679_615_594_41, "x", 2),
            term(0.014_864_068_210_340_151, "x", 4),
        ],
        product: vec![
            constant(0.030_695_712_853_336_877),
            term(-0.034_333_886_703_901_46, "x", 1),
        ],
        coupling: vec![constant(0.000_4)],
        minima: json!([[-1.162_894_542], [1.162_449_362]]),
        crossings: json!([[-1.982_373_115], [0.117_714_450]]),
        ..Model::shipped()
    };
    let report = model.run("two-wells-inverted", &[2.014_101_78], &[1000.0, 300.0]);
    for row in report["results"].as_array().unwrap() {
        let exact = number(row, "exact_rate_per_s");
        assert_eq!(row["status"], "ok", "{row}");
        assert!(
            (number(row, "rate_per_s") / exact - 1.0).abs() < 0.03,
            "{row}"
        );
        assert!(holds(row, exact), "{row}");
        assert!(number(row, "ln_rate_error") < 0.3, "{row}");
        let well = &row["time_integral"]["minimum_bohr"][0];
        assert!(
            (well.as_f64().unwrap() - 1.162_449_362).abs() < 1e-6,
            "{row}"
        );
        let paths = row["paths"].as_array().unwrap();
        assert_eq!(paths.len(), 4, "{row}");
        assert!(number(&paths[3], "rate_per_s") < 0.05 * exact, "{row}");
    }
}

/// A line falls through the outer wall of the left well at two places. The rate is that of the left
/// well alone. The right well has no path, and in the second model its integral has no error.
#[test]
fn a_line_across_an_outer_wall_has_the_integral_of_the_near_well() {
    let steep = Model {
        reactant: vec![
            constant(0.025_337_111_958_721_75),
            term(0.000_306_937_837_590_707_7, "x", 1),
            term(-0.058_739_566_218_543_24, "x", 2),
            term(0.034_429_790_680_151_88, "x", 4),
        ],
        product: vec![
            constant(-0.112_218_005_984_011_33),
            term(-0.103_458_484_315_647_1, "x", 1),
        ],
        coupling: vec![constant(0.000_4)],
        minima: json!([[-0.924_902_003], [0.922_289_281]]),
        crossings: json!([[-1.242_368_712], [-1.184_987_989]]),
        ..Model::shipped()
    };
    let flat = Model {
        reactant: vec![
            constant(0.033_138_218_095_692_79),
            term(0.003_299_939_824_981_247_4, "x", 1),
            term(-0.035_328_416_321_133_434, "x", 2),
            term(0.010_803_849_677_432_654, "x", 4),
        ],
        product: vec![
            constant(-0.018_068_018_737_109_302),
            term(-0.013_551_723_856_866_31, "x", 1),
        ],
        coupling: vec![constant(0.000_4)],
        minima: json!([[-1.301_409_653], [1.254_643_334]]),
        crossings: json!([[-1.424_618_240], [-1.343_131_905]]),
        ..Model::shipped()
    };
    for (name, model, limited) in [("steep-wall", steep, false), ("flat-wall", flat, true)] {
        let report = model.run(name, &[1.007_825_03], &[1000.0]);
        let row = &report["results"][0];
        let exact = number(row, "exact_rate_per_s");
        assert_eq!(row["status"], "ok", "{row}");
        assert!(
            (number(row, "rate_per_s") / exact - 1.0).abs() < 0.03,
            "{row}"
        );
        assert!(holds(row, exact), "{row}");
        // The path has 2.5 to 3.5 times the exact rate.
        assert!(
            number(&row["paths"][2], "rate_per_s") > 2.5 * exact,
            "{row}"
        );
        let other = &row["time_integral"]["other_wells"][0];
        assert_eq!(!other.is_null(), limited, "{row}");
        if limited {
            assert!(!other["refusal"].is_null(), "{row}");
            assert!(
                number(other, "ln_rate_limit") < number(row, "ln_rate") - 3.0,
                "{row}"
            );
        }
    }
}

/// Both states share a coordinate with two equal wells, so the rate is that of the first coordinate
/// alone.
#[test]
fn two_equal_wells_in_a_shared_coordinate_change_no_rate() {
    let temperatures = [1000.0, 526.0, 316.0];
    let one = soft_well(&["x"]);
    let mut two = soft_well(&["x"]);
    for state in [&mut two.reactant, &mut two.product] {
        state.extend([constant(0.005), term(-0.01, "y", 2), term(0.005, "y", 4)]);
    }
    two.coordinates = json!(["x", "y"]);
    two.minima = json!([[0.0, -1.0], [0.0, 1.0]]);
    let hop = -1.052_306_537_629_97;
    two.crossings = json!([[hop, -1.0], [hop, 1.0]]);
    let one = one.run("one-soft-well", &[BARRIER_MASS], &temperatures);
    let two = two.run("two-soft-wells", &[BARRIER_MASS; 2], &temperatures);
    let rows = |report: &Value| report["results"].as_array().unwrap().clone();
    for (one, two) in rows(&one).iter().zip(&rows(&two)) {
        assert_eq!(two["status"], "ok", "{two}");
        assert!(holds(two, number(one, "exact_rate_per_s")), "{two}");
        let two = &of_instanton(two);
        let found = &two["time_integral"];
        let others = found["other_wells"].as_array().unwrap();
        assert_eq!(others.len(), 1, "{two}");
        let ratio = |key: &str| {
            (number(found, key) + number(&others[0], key)) / number(&one["time_integral"], key)
        };
        // The next order of the shared coordinate is zero only as far as the elements resolve it, and
        // the share of each contour depends on it.
        assert!((ratio("leading_rate_per_s") - 1.0).abs() < 0.005, "{two}");
        assert!((ratio("rate_per_s") - 1.0).abs() < 0.01, "{two}");
        assert!(
            (number(two, "rate_per_s") / number(one, "rate_per_s") - 1.0).abs() < 0.01,
            "{two}"
        );
    }
}

/// A line falls through the outer wall of the left well at two places. Both paths start in that
/// well, and its integral has both.
#[test]
fn a_crossing_behind_an_inverted_one_does_not_count_again_with_two_wells() {
    let vibration = 0.5 * 12.0 * 1822.888_486 * (1000.0 * 4.556_335e-6_f64).powi(2);
    let model = Model {
        coordinates: json!(["x", "y"]),
        reactant: vec![
            constant(0.026_528_699_868_194_18),
            term(-0.002_967_838_870_702_183, "x", 1),
            term(-0.035_489_866_522_648_066, "x", 2),
            term(0.013_624_660_628_712_66, "x", 4),
            term(vibration, "y", 2),
        ],
        product: vec![
            constant(-0.104_355_248_043_209_56),
            term(-0.085_203_850_615_382_58, "x", 1),
            term(vibration, "y", 2),
        ],
        coupling: vec![constant(0.000_4)],
        minima: json!([[-1.119_722_460, 0.0], [1.161_591_297, 0.0]]),
        crossings: json!([[-1.360_267_801, 0.0], [-1.659_330_904, 0.0]]),
    };
    let report = model.run("two-wells-one-wall", &[1.007_825_03, 12.0], &[300.0]);
    let row = &report["results"][0];
    // Each crossing has two wells, and both paths of the left one stay in the list.
    assert!(row["paths"][0]["rate_per_s"].is_f64(), "{row}");
    assert!(row["paths"][2]["rate_per_s"].is_f64(), "{row}");
    // The vibration changes nothing, so this is the exact rate of the one coordinate.
    let exact = 4.920_016_502e8;
    assert_eq!(row["status"], "ok", "{row}");
    assert!(
        (number(row, "rate_per_s") / exact - 1.0).abs() < 0.03,
        "{row}"
    );
    assert!(holds(row, exact), "{row}");
}

/// Both states share a coordinate with two wells and a low barrier, so the rate is that of the first
/// coordinate. The line falls through each well at two places. A path from one well can end in the
/// other one, and no path behind an inverted crossing counts again.
#[test]
fn no_well_counts_a_crossing_behind_an_inverted_one_again() {
    let square = (0.003_f64 / 0.05).sqrt();
    let side = square.sqrt();
    let shared = |well: Vec<Value>| -> Vec<Value> {
        let barrier = [
            constant(0.003),
            term(-0.1 * square, "y", 2),
            term(0.05, "y", 4),
        ];
        well.into_iter().chain(barrier).collect()
    };
    let [near, far] = [0.423_982_782, 0.881_853_611];
    let model = Model {
        coordinates: json!(["x", "y"]),
        reactant: shared(vec![
            term(0.389_269_394_489_447_2, "x", 2),
            term(-0.683_653_660_399_093_6, "x", 3),
            term(0.710_572_360_198_231_8, "x", 4),
            term(-0.439_558_965_097_994_36, "x", 5),
            term(0.350_283_438_103_792_7, "x", 6),
        ]),
        product: shared(vec![
            constant(-0.108_611_265_743_674_32),
            term(0.343_069_958_085_117_75, "x", 1),
        ]),
        coupling: vec![constant(0.000_4)],
        minima: json!([[0.0, -side], [0.0, side]]),
        crossings: json!([[near, -side], [near, side], [far, -side], [far, side]]),
    };
    let one = Model {
        coordinates: json!(["x"]),
        reactant: model.reactant[..5].to_vec(),
        product: model.product[..2].to_vec(),
        coupling: model.coupling.clone(),
        minima: json!([[0.0]]),
        crossings: json!([[near], [far]]),
    };
    let one = one.run("one-well-crossed-twice", &[1.007_825_03], &[1000.0]);
    let exact = number(&one["results"][0], "exact_rate_per_s");
    let report = model.run("low-barrier", &[1.007_825_03, 2.014_101_78], &[1000.0]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    let ratio = number(row, "rate_per_s") / exact;
    assert!((ratio - 1.0).abs() < 0.05, "{ratio} {row}");
    assert!(holds(row, exact), "{row}");
    let others = row["time_integral"]["other_wells"].as_array().unwrap();
    assert_eq!(others.len(), 1, "{row}");
}

/// The inverted crossing is at the barrier between the left well and the middle one. The right well is
/// on the far side of the middle one, so it is not at that barrier and has its integral.
#[test]
fn a_well_behind_another_one_is_not_at_the_barrier() {
    let model = Model {
        reactant: vec![
            constant(1.049_885_894_449_97e-5),
            term(0.002_046_676_960_063_355, "x", 1),
            term(0.099_761_849_416_566_78, "x", 2),
            term(-0.148_336_369_622_172_86, "x", 4),
            term(0.056_689_440_956_295_07, "x", 6),
        ],
        product: vec![
            constant(-0.004_389_979_722_373_66),
            term(-0.062_128_890_867_885_714, "x", 1),
        ],
        coupling: vec![constant(0.000_4)],
        minima: json!([[-0.010_261_026], [-1.138_345_334], [1.132_753_614]]),
        crossings: json!([[-0.077_923_466]]),
        ..Model::shipped()
    };
    let report = model.run("three-wells", &[2.014_101_78], &[1000.0, 300.0]);
    for row in report["results"].as_array().unwrap() {
        let ratio = number(row, "rate_per_s") / number(row, "exact_rate_per_s");
        assert!((ratio - 1.0).abs() < 0.15, "{ratio} {row}");
        assert_eq!(row["status"], "ok", "{row}");
    }
}

/// The right well is at the barrier with the inverted crossing. Its path is refused, and its integral
/// has a small error. The outer crossing that the second file adds changes little.
#[test]
fn a_well_at_the_barrier_with_a_refused_path_has_its_integral() {
    let model = |crossings: Value| Model {
        reactant: vec![
            constant(1.746_055_442_677_186_6e-6),
            term(0.000_976_628_170_222_636, "x", 1),
            term(0.136_569_422_833_253_1, "x", 2),
            term(-0.319_750_278_026_463_44, "x", 4),
            term(0.190_752_247_744_383_68, "x", 6),
        ],
        product: vec![
            constant(0.067_368_154_712_831_32),
            term(-0.107_190_334_544_150_65, "x", 1),
            term(0.034_082_929_537_913_35, "x", 2),
        ],
        coupling: vec![constant(0.000_4)],
        minima: json!([[-0.003_575_788], [-0.911_966_064], [0.910_070_530]]),
        crossings,
        ..Model::shipped()
    };
    let rate = |name: &str, crossings: Value| {
        let report = model(crossings).run(name, &[2.014_101_78], &[1000.0]);
        let row = &report["results"][0];
        assert_eq!(row["status"], "ok", "{row}");
        number(row, "rate_per_s")
    };
    let one = rate("barrier-well-alone", json!([[0.563_564_502]]));
    let all = rate(
        "barrier-well-all",
        json!([[-1.316_234_513], [0.563_564_502]]),
    );
    assert!((one / all - 1.0).abs() < 0.02, "{one} {all}");
}

/// A well between two others of a different shape, with a product that is a line.
fn three_wells(reactant: [f64; 5], product: [f64; 2], minima: [f64; 3], crossing: f64) -> Model {
    let powers = [0, 1, 2, 4, 6];
    let term = |(c, n): (f64, i32)| match n {
        0 => constant(c),
        _ => term(c, "x", n),
    };
    Model {
        reactant: reactant.into_iter().zip(powers).map(term).collect(),
        product: product.into_iter().zip(powers).map(term).collect(),
        coupling: vec![constant(0.000_4)],
        minima: json!(minima.map(|x| [x])),
        crossings: json!([[crossing]]),
        ..Model::shipped()
    }
}

/// With the harmonic shares of the wells the rate is 0.72 times the exact one. The two-loop term
/// gives the same rate for more coordinates.
#[test]
fn wells_of_different_shape_have_their_anharmonic_shares() {
    let model = three_wells(
        [
            2.504_593_555_904_916_4e-6,
            0.000_873_180_042_311_092_1,
            0.076_108_632_059_311_23,
            -0.125_475_163_619_071_43,
            0.053_006_965_521_537_434,
        ],
        [-0.052_073_445_366_541_175, -0.048_799_561_124_567_396],
        [
            -0.005_737_028_694_644_4,
            -1.082_513_262_447_386,
            1.079_417_097_000_409_3,
        ],
        -1.093_152_624_130_955_5,
    );
    let one = model.run("three-shares", &[2.014_101_78], &[300.0]);
    let row = &one["results"][0];
    let exact = number(row, "exact_rate_per_s");
    assert_eq!(row["status"], "ok", "{row}");
    assert!(
        (number(row, "rate_per_s") / exact - 1.0).abs() < 0.08,
        "{row}"
    );
    assert!(holds(row, exact), "{row}");
    let two = with_a_vibration(model, None);
    let two = two.run("three-shares-two", &[2.014_101_78; 2], &[300.0]);
    let two = of_instanton(&two["results"][0]);
    let ratio = number(&two, "rate_per_s") / number(row, "rate_per_s");
    assert!((ratio - 1.0).abs() < 1e-5, "{two}");
}

/// The path is too high here. With one coordinate the distance to the exact rate is the bar, and
/// the row says so. A second coordinate changes nothing in the rate, but there is no exact one to
/// compare with.
#[test]
fn the_bar_of_three_wells_holds_the_exact_rate() {
    let model = three_wells(
        [
            0.004_537_257_162_833_91,
            0.001_758_241_781_802_376_5,
            0.083_470_096_242_593_22,
            -0.149_998_586_669_927_57,
            0.065_584_336_013_683_98,
        ],
        [-0.010_135_611_717_919_92, -0.070_661_426_064_044_8],
        [
            -1.078_775_892_904_172_2,
            1.073_907_994_212_886_6,
            -0.010_536_369_435_362_543,
        ],
        -0.281_285_755_634_732_74,
    );
    let one = model.run("three-bars", &[1.007_825_03], &[300.0]);
    let two = with_a_vibration(model, None);
    let two = two.run("three-bars-two", &[1.007_825_03; 2], &[300.0]);
    let (one, two) = (&one["results"][0], &two["results"][0]);
    let exact = number(one, "exact_rate_per_s");
    let text = "the error bar is the distance to the exact rate";
    for (row, compared) in [(one, true), (two, false)] {
        assert!(holds(row, exact), "{row}");
        assert!(
            (number(row, "rate_per_s") / exact).ln().abs() < 0.2,
            "{row}"
        );
        let warning = row["warning"].as_str().unwrap_or_default();
        assert_eq!(warning.contains(text), compared, "{row}");
    }
}

/// The middle well is on the inverted side, and its lowest level is above the crossing. The
/// integral over the energy made its rate 21 times the exact one.
#[test]
fn a_well_with_its_levels_above_the_crossing_keeps_the_rate_of_its_path() {
    let model = three_wells(
        [
            1.222_701_124_284_244_5e-5,
            0.002_204_383_058_501_480_4,
            0.099_370_935_014_426_97,
            -0.121_853_632_139_121_47,
            0.038_026_748_468_669_42,
        ],
        [0.091_496_442_442_429_15, -0.071_156_533_245_563_56],
        [
            -0.011_095_038_652_841_46,
            -1.262_906_405_857_042_7,
            1.257_047_964_411_359_7,
        ],
        1.184_878_723_734_619_4,
    );
    let report = model.run("three-above", &[2.014_101_78], &[300.0]);
    let row = &report["results"][0];
    let exact = number(row, "exact_rate_per_s");
    assert!(number(row, "rate_per_s") < 1.5 * exact, "{row}");
    assert!(holds(row, exact), "{row}");
}

/// Two wells in front of a barrier, which are in the file, and a third one behind it.
fn one_barrier_more(reactant: [f64; 7], product: [f64; 2], minima: Value, crossing: f64) -> Model {
    let polynomial = |powers: &[f64]| {
        let term = |(c, n): (&f64, i32)| match n {
            0 => constant(*c),
            _ => term(*c, "x", n),
        };
        powers.iter().zip(0..).map(term).collect()
    };
    Model {
        reactant: polynomial(&reactant),
        product: polynomial(&product),
        coupling: vec![constant(4e-4)],
        minima,
        crossings: json!([[crossing]]),
        ..Model::shipped()
    }
}

/// The third well is 14 kcal/mol above the first one and next to the crossing. Without it the rate
/// is 0.045 times the exact one. In two coordinates it lies on the line through the crossing.
#[test]
fn a_well_that_the_file_does_not_list_has_its_rate() {
    let mut model = one_barrier_more(
        [
            0.0,
            0.031_564_240_746_090_745,
            -0.013_162_779_140_612_99,
            -0.018_494_492_757_045_213,
            0.002_051_347_670_526_678,
            0.004_131_691_907_646_869,
            0.000_729_066_725_191_803_1,
        ],
        [0.068_741_071_923_303_14, -0.072_970_164_317_316_7],
        json!([[-3.0], [-1.223_241_748_977_796_5]]),
        0.810_056_103_649_281_9,
    );
    let config = [246.7];
    let text = "which `minima_bohr` does not have";
    let run = |model: &Model, name: &str, masses: &[f64]| {
        let report = model.run(name, masses, &config);
        let warning = report["results"][0]["warning"].as_str().unwrap_or_default();
        (report["results"][0].clone(), warning.contains(text))
    };
    let (unlisted, says_so) = run(&model, "unlisted", &[2.014]);
    assert!(says_so, "{unlisted}");
    let exact = number(&unlisted, "exact_rate_per_s");
    assert!(
        (number(&unlisted, "rate_per_s") / exact).ln().abs() < 0.3,
        "{unlisted}"
    );
    model
        .minima
        .as_array_mut()
        .unwrap()
        .push(json!([1.325_764_779_969_813_8]));
    let (listed, says_so) = run(&model, "all-listed", &[2.014]);
    assert!(!says_so, "{listed}");
    model.minima.as_array_mut().unwrap().pop();
    let (two, says_so) = run(&with_a_vibration(model, None), "unlisted-two", &[2.014; 2]);
    assert!(says_so, "{two}");
    assert_eq!(two["known_rate"]["source"], "one-coordinate", "{two}");
    assert!(
        (number(&two, "rate_per_s") / exact - 1.0).abs() < 1e-6,
        "{two}"
    );
    let two = of_instanton(&two);
    // In two coordinates the shares come from the two-loop term and not from the levels.
    for (row, tolerance) in [(&listed, 1e-3), (&two, 0.02)] {
        let ratio = number(row, "rate_per_s") / number(&unlisted, "rate_per_s");
        assert!((ratio - 1.0).abs() < tolerance, "{row}");
    }
}

/// The other well is 24 kcal/mol deeper and 12 times as far away as the crossing. Without it the
/// rate at 300 K is `10^17` times the exact one.
#[test]
fn a_well_far_behind_a_near_crossing_is_found() {
    let model = Model {
        reactant: vec![
            term(0.04, "x", 2),
            term(0.08 / 1.8, "x", 3),
            term(0.08 / 7.68, "x", 4),
        ],
        product: vec![constant(0.011_972_222_222_222_2), term(-0.05, "x", 1)],
        coupling: vec![constant(4e-4)],
        minima: json!([[0.0]]),
        crossings: json!([[0.2]]),
        ..Model::shipped()
    };
    let report = model.run("far-deep-well", &[2.0], &[300.0]);
    let row = &report["results"][0];
    assert!(log10_ratio_to_exact(row).abs() < 0.3, "{row}");
}

/// The crossing is lower than the middle well, which has a third of the reactant. Without this well
/// the rate is 1.4 times too high.
#[test]
fn a_well_above_a_low_crossing_counts() {
    let mut model = Model {
        product: vec![
            constant(-0.047_323_780_164_621_44),
            term(-0.027_364_485_109_518_482, "x", 1),
            term(0.008_308_181_922_603_894, "x", 2),
        ],
        crossings: json!([[-1.296_828_289_530_221_7], [-1.273_903_412_493_380_6]]),
        ..one_barrier_more(
            [
                0.003_905_366_492_774_031,
                0.001_076_764_273_076_113,
                0.065_159_763_092_059_41,
                0.0,
                -0.091_677_845_139_776_06,
                0.0,
                0.031_396_176_827_441_62,
            ],
            [0.0; 2],
            json!([[-1.218_002_619_624_885_9], [1.214_179_851_092_319_4]]),
            0.0,
        )
    };
    let run = |model: &Model, name: &str| {
        let report = model.run(name, &[2.01410178], &[300.0]);
        number(&report["results"][0], "rate_per_s")
    };
    let unlisted = run(&model, "above-crossing");
    let middle = json!([-0.008_264_081_889_665_235]);
    model.minima.as_array_mut().unwrap().push(middle);
    let listed = run(&model, "above-crossing-listed");
    assert!(
        (unlisted / listed - 1.0).abs() < 1e-3,
        "{unlisted:e} {listed:e}"
    );
}

/// The well has almost no curvature at its minimum, and its harmonic partition function is far too
/// large. The path is a normal one, and its rate is 0.0039 times the exact one.
#[test]
fn a_normal_rate_far_from_the_exact_one_is_refused() {
    let model = Model {
        reactant: vec![term(1e-7, "x", 2), term(0.02, "x", 4)],
        product: vec![constant(0.020_592_036), term(-0.03, "x", 1)],
        coupling: vec![constant(4e-4)],
        minima: json!([[0.0]]),
        crossings: json!([[0.6]]),
        ..Model::shipped()
    };
    let config = states("flat-well", &model.file(), &[2.0], &[300.0]);
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(3));
    let row = &report(&output)["results"][0];
    assert_eq!(row["status"], "refused", "{row}");
    assert!(row["rate_per_s"].is_null(), "{row}");
    assert!(number(row, "exact_rate_per_s") > 0.0, "{row}");
    let time = number(&row["paths"][0], "product_time_fraction");
    assert!((0.0..1.0).contains(&time), "{row}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    let named = reason.ends_with("times the exact one. The exact rate is in exact_rate_per_s");
    assert!(named, "{reason}");
}

/// The crossing is 0.1 quanta above the bottom of the right one of two wells, and the path through it
/// has merged with another one. The rate is that of a sum over levels with Airy functions.
#[test]
fn a_crossing_without_a_path_has_the_exact_rate_of_the_coordinate_that_is_left() {
    let model = Model {
        reactant: vec![
            constant(0.011_149_711_729_529_62),
            term(-0.000_589_323_323_056_909_3, "x", 1),
            term(-0.009_831_703_425_414_6, "x", 2),
            term(-0.000_305_937_975_427_896_2, "x", 3),
            term(0.002_558_300_150_895_912, "x", 4),
        ],
        product: vec![
            constant(-0.010_966_257_234_782_66),
            term(0.009_126_971_773_609_346, "x", 1),
        ],
        coupling: vec![constant(4e-4)],
        minima: json!([[1.446_046_862_252_541], [-1.326_330_308_821_606_5]]),
        crossings: json!([[1.266_546_862_252_542_2], [1.928_299_002_834_995_8]]),
        ..Model::shipped()
    };
    let report = with_a_vibration(model, None).run("no-path", &[1.007_825_03, 12.0], &[1000.0]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    assert!(
        (number(row, "rate_per_s") / 3.827_368e12 - 1.0).abs() < 1e-5,
        "{row}"
    );
    assert!(row["action"].is_null(), "{row}");
    assert_eq!(row["known_rate"]["instanton"]["status"], "refused", "{row}");
}

/// A deuterium atom whose product has a well behind the crossing and is open only behind a far barrier.
/// The exact rate is 1e-88 times that of the path. The second well of the reactant is not listed.
fn open_behind_a_far_barrier() -> Model {
    Model {
        reactant: vec![
            constant(0.010_833_236_407_175_189),
            term(-5.761_467_266_436_633e-6, "x", 1),
            term(-0.032_657_560_506_266_14, "x", 2),
            term(0.024_622_798_153_279_84, "x", 4),
        ],
        product: vec![
            constant(-0.003_403_896_321_994_719),
            term(-0.049_662_765_543_574_38, "x", 1),
            term(-0.032_657_560_506_266_14, "x", 2),
            term(0.023_336_994_615_213_02, "x", 4),
            term(-0.004_484_691_738_547_705, "x", 5),
        ],
        coupling: vec![constant(4e-4)],
        minima: json!([[-0.814_300_395_445_843_8]]),
        crossings: json!([[-0.286_709_458_091_585_6]]),
        ..Model::shipped()
    }
}

/// A vibration that cancels leaves the exact rate, and one with a term of its own leaves none.
#[test]
fn a_refused_path_has_the_exact_rate_of_the_coordinate_that_is_left() {
    let model = open_behind_a_far_barrier();
    let refused = |name: &str, model: &Model, masses: &[f64]| {
        let config = states(name, &model.file(), masses, &[1000.0]);
        let output = golden_rule(&config, &[]);
        assert_eq!(output.status.code(), Some(3));
        let row = report(&output)["results"][0].clone();
        assert_eq!(row["status"], "refused", "{row}");
        assert!(row["rate_per_s"].is_null(), "{row}");
        row
    };
    let one = refused("open-behind-a-far-barrier", &model, &[2.0]);
    let mut both = with_a_vibration(model, None);
    let two = both.run("open-with-a-vibration", &[2.0, 2.0], &[1000.0]);
    let two = &two["results"][0];
    assert_eq!(two["status"], "ok", "{two}");
    assert!(two["refusal"].is_null(), "{two}");
    let exact = number(&one, "exact_rate_per_s");
    let away = (number(two, "rate_per_s") / exact - 1.0).abs();
    assert!(away < 1e-9, "{two}");
    let known = &two["known_rate"];
    assert_eq!(known["source"], "one-coordinate", "{known}");
    assert_eq!(known["instanton"]["status"], "refused", "{known}");
    let reason = known["instanton"]["refusal"]["reason"].as_str().unwrap();
    let named = reason.contains("times the exact one of the states without y, which is the same");
    assert!(named, "{reason}");
    both.product
        .push(json!({ "coefficient": 0.001, "powers": { "x": 1, "y": 2 } }));
    let row = refused("open-with-a-small-term", &both, &[2.0, 2.0]);
    let reason = row["refusal"]["reason"].as_str().unwrap();
    let named = reason.contains("times the exact one of the states without y. The terms of y");
    assert!(named, "{reason}");
}

/// The same product next to a harmonic reactant with one well, where the levels of both states have a
/// rate as well: that of the first pass.
#[test]
fn a_rate_from_the_levels_is_compared_with_the_states_without_a_vibration_too() {
    let place = -0.8;
    let model = Model {
        reactant: vec![
            constant(0.05 * place * place),
            term(-0.1 * place, "x", 1),
            term(0.05, "x", 2),
        ],
        product: vec![
            constant(-0.003_403_896_321_994_719),
            term(-0.049_662_765_543_574_38, "x", 1),
            term(-0.032_657_560_506_266_14, "x", 2),
            term(0.023_336_994_615_213_02, "x", 4),
            term(-0.004_484_691_738_547_705, "x", 5),
        ],
        coupling: vec![constant(4e-4)],
        minima: json!([[place]]),
        crossings: json!([[-0.347035563496]]),
        ..Model::shipped()
    };
    let mut both = with_a_vibration(model, None);
    // Without this small term the row has the exact rate.
    both.product
        .push(json!({ "coefficient": 0.001, "powers": { "x": 1, "y": 2 } }));
    let config = states(
        "levels-with-a-vibration",
        &both.file(),
        &[2.0, 2.0],
        &[1000.0],
    );
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(3));
    let row = report(&output)["results"][0].clone();
    assert!(row["coupled_levels"]["functions"].is_u64(), "{row}");
    assert_eq!(row["status"], "refused", "{row}");
    assert!(row["rate_per_s"].is_null(), "{row}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    let named = reason.contains("times the exact one of the states without y");
    assert!(named, "{reason}");
}

/// The vibration has a large term with the coordinate of the reaction, so no exact rate says that the
/// first pass is wrong.
#[test]
fn a_path_into_a_product_that_a_barrier_closes_has_no_known_error() {
    let mut closed = with_a_vibration(open_behind_a_far_barrier(), None);
    for state in [&mut closed.reactant, &mut closed.product] {
        state.push(json!({ "coefficient": 0.015, "powers": { "x": 1, "y": 2 } }));
    }
    let row = &closed.run("closed-to-a-path", &[2.0; 2], &[300.0])["results"][0];
    assert_eq!(row["status"], "approximate", "{row}");
    assert!(number(row, "rate_per_s") > 1e9, "{row}");
    assert!(row["ln_rate_error"].is_null(), "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("the energy of the path closes the product"),
        "{warning}"
    );
    assert!(!warning.contains("error bar"), "{warning}");
}

/// The product turns up behind the crossing too, but the path is above the barrier. The exact rate of
/// the states without the vibration is within 2 % of that of the path.
#[test]
fn a_path_above_the_barrier_of_the_product_keeps_its_status() {
    let open = Model {
        reactant: vec![
            term(0.009_302_128_574_791_606, "x", 2),
            term(0.000_125_436_708_248_927_2, "x", 4),
        ],
        product: vec![
            constant(0.423_124_438_522_787_2),
            term(-0.355_702_073_947_697_76, "x", 1),
            term(0.094_319_984_024_12, "x", 2),
            term(-0.007_955_323_257_837_602, "x", 3),
        ],
        coupling: vec![constant(1e-5)],
        minima: json!([[0.0]]),
        crossings: json!([[1.883_756_113_847_802_3]]),
        ..Model::shipped()
    };
    let masses = [1.455_069_239_661_226_1, 2.0];
    let one = &open.run("above-the-barrier", &masses[..1], &[1000.0])["results"][0];
    let exact = number(one, "exact_rate_per_s");
    let two = with_a_vibration(open, None).run("above-the-barrier-two", &masses, &[1000.0]);
    let two = &two["results"][0];
    assert_eq!(two["status"], "ok", "{two}");
    assert!(
        (number(two, "rate_per_s") / exact - 1.0).abs() < 0.02,
        "{two}"
    );
}

fn deep_neighbour() -> Model {
    let mut model = one_barrier_more(
        [
            0.0,
            -0.004_364_078_186_024_603,
            -0.015_952_034_049_083_085,
            0.003_805_422_885_137_931,
            0.020_235_304_540_422_07,
            0.010_933_903_953_997_752,
            0.001_671_407_925_247_396_2,
        ],
        [-0.035_363_855_547_158_034, -0.135_293_892_266_002_22],
        json!([[-3.0], [-1.137_327_972_411_765_5]]),
        -0.261_850_095_784_402_66,
    );
    model
        .minima
        .as_array_mut()
        .unwrap()
        .push(json!([0.544_489_819_005_569_3]));
    model
}

/// The first well is 17 kcal/mol deeper than the others. The tails of its levels counted as levels
/// of the others and made the rate 21 times the exact one.
#[test]
fn a_deep_well_gives_no_levels_to_the_others() {
    let model = deep_neighbour();
    let report = model.run("deep-neighbour", &[1.007_192_7], &[157.3]);
    // The program has no exact rate here. This one is from steps with 45 digits.
    let ratio = number(&report["results"][0], "rate_per_s") / 2.9553e-09;
    assert!(ratio.ln().abs() < 0.3, "{report}");
}

const DEEP_WELL_FAR_AWAY: [f64; 7] = [
    0.0,
    0.013_542_030_854_431_857,
    -0.018_789_324_641_797_892,
    -0.014_637_909_707_765_418,
    0.009_702_018_686_975_379,
    0.008_501_793_150_314_298,
    0.001_458_479_166_172_498_2,
];

/// The rates of the paths over the exact ones on the line, from the paths that have both.
fn on_the_line(row: &Value) -> Vec<f64> {
    let paths = row["paths"].as_array().unwrap().iter();
    paths
        .filter(|path| path["rate_per_s"].is_f64())
        .filter_map(|path| path["instanton_over_exact_on_line"].as_f64())
        .collect()
}

/// The first well is eleven times as far from the third one as the crossing is, and it has nearly
/// all of the population. Without it the instanton was 8e6 times the exact rate on the line.
#[test]
fn the_check_on_the_line_finds_a_deep_well_far_behind_the_crossing() {
    let model = one_barrier_more(
        DEEP_WELL_FAR_AWAY,
        [0.049_254_428_431_691_97, -0.095_108_855_921_864_55],
        json!([
            [-3.0],
            [-1.054_094_544_366_912_7],
            [0.852_221_698_709_019_2]
        ]),
        0.506_482_447_146_310_5,
    );
    let one = model.run("far-deep-well", &[12.0], &[300.0]);
    let exact = number(&one["results"][0], "exact_rate_per_s");
    let two = with_a_vibration(model, None).run("far-deep-well-two", &[12.0; 2], &[300.0]);
    let row = &two["results"][0];
    assert!(row["exact_rate_per_s"].is_null(), "{row}");
    let rate = number(row, "rate_per_s");
    assert!((rate / exact).ln().abs() < 0.3, "{row}");
    let ratios = on_the_line(row);
    assert!(!ratios.is_empty(), "{row}");
    assert!(ratios.iter().all(|ratio| ratio.ln().abs() < 0.3), "{row}");
}

/// The path from the second well has most of the rate, and this well has no level below the barrier
/// around it. Without it the instanton was 0.09 times the exact rate on the lines from the others.
#[test]
fn the_check_on_the_line_has_the_path_of_a_listed_well_without_a_level() {
    let model = with_a_vibration(deep_neighbour(), None);
    let report = model.run("deep-neighbour-two", &[1.007_192_7; 2], &[196.6]);
    let row = &report["results"][0];
    assert!(row["exact_rate_per_s"].is_null(), "{row}");
    let ratios = on_the_line(row);
    assert_eq!(ratios.len(), 3, "{row}");
    assert!(ratios.iter().all(|ratio| ratio.ln().abs() < 0.3), "{row}");
}

/// The lowest point of the product at 0.7 bohr is above the reactant, and the cold path runs down to
/// it. The exact rate on the line has a product that falls on, and its rate is 3e5 times larger.
#[test]
fn a_path_that_rests_in_the_product_has_no_ratio_on_the_line() {
    let model = Model {
        coordinates: json!(["x", "y"]),
        reactant: vec![term(0.1, "x", 2), term(0.05, "y", 2)],
        product: vec![
            constant(0.25),
            term(-0.7, "x", 1),
            term(0.5, "x", 2),
            term(0.05, "y", 2),
            json!({"coefficient": 0.01, "powers": {"x": 1, "y": 2}}),
        ],
        minima: json!([[0.0, 0.0]]),
        crossings: json!([[0.5, 0.0]]),
        coupling: vec![constant(1e-6)],
    };
    let report = model.run("rests-in-the-product", &[1.007_192_7; 2], &[200.0, 1500.0]);
    let [cold, warm] = [0, 1].map(|row| &report["results"][row]);
    assert_eq!(cold["status"], "approximate", "{cold}");
    assert!(cold["rate_per_s"].is_f64(), "{cold}");
    assert!(on_the_line(cold).is_empty(), "{cold}");
    let warning = cold["warning"].as_str().unwrap();
    assert!(warning.contains("the product turns up again"), "{warning}");
    assert!(cold["ln_rate_error"].is_null(), "{cold}");
    assert_eq!(warm["status"], "ok", "{warm}");
    assert!((on_the_line(warm)[0] - 0.94).abs() < 0.01, "{warm}");
}

/// The third minimum has no level of its own. The rate is 1.35 times the exact one, which shows it.
/// A product that turns up again far away has no exact rate, and the row says what is missing. The
/// average over its levels is thousands of times too high there and does not refuse the row.
#[test]
fn a_minimum_without_a_level_next_to_the_crossing_has_a_warning() {
    let mut model = one_barrier_more(
        [
            0.0,
            0.021_198_361_466_401_895,
            -0.044_013_879_779_815_09,
            -0.007_935_165_558_933_002,
            0.035_576_405_678_756_49,
            0.019_551_259_949_111_815,
            0.002_844_335_141_384_557_6,
        ],
        [0.016_510_731_445_806_254, -0.042_187_209_899_109_845],
        json!([[-3.0], [-1.282_566_185_888_697_4]]),
        0.334_466_152_057_632_36,
    );
    let report = model.run("flat-minimum", &[2.014], &[226.2]);
    let row = &report["results"][0];
    let ratio = number(row, "rate_per_s") / number(row, "exact_rate_per_s");
    assert!((ratio - 1.35).abs() < 0.01, "{row}");
    let error = number(row, "ln_rate_error");
    assert!(error >= ratio.ln(), "{row}");

    model.product.push(term(1e-4, "x", 2));
    let report = model.run("flat-minimum-bound", &[2.014], &[226.2]);
    let row = &report["results"][0];
    assert!(number(row, "rate_per_s") > 0.0, "{row}");
    assert_eq!(row["status"], "approximate", "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("has no level below the barrier"),
        "{warning}"
    );
}

/// The middle well is on the inverted side and has no path, and its integral has no error. Its part
/// was 8000 times the exact rate.
#[test]
fn a_well_that_can_add_more_than_the_others_refuses_the_row() {
    let model = three_wells(
        [
            0.004_490_681_448_568_827,
            0.002_412_899_625_767_846,
            0.141_256_495_043_810_88,
            -0.323_827_521_253_077_34,
            0.182_397_800_060_818_88,
        ],
        [0.047_306_781_135_238_826, -0.041_933_403_131_415_79],
        [
            -0.948_180_445_465_203,
            -0.008_543_704_100_116_28,
            0.944_121_704_845_505_8,
        ],
        0.557_368_641_062_827_6,
    );
    let output = golden_rule(
        &states("three-unknown", &model.file(), &[1.007_825_03], &[300.0]),
        &[],
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let row = &report["results"][0];
    assert_eq!(row["status"], "refused", "{row}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("a well without a rate"), "{reason}");
}

/// Two of the four crossings have no path from any well. The rate of the other two was printed, and
/// the golden-rule sum over the levels is about 50 times larger.
#[test]
fn a_crossing_without_a_path_that_can_add_more_than_the_others_refuses_the_row() {
    let model = three_wells(
        [
            0.004_380_502_246_318_264,
            0.003_328_915_601_852_436_4,
            0.216_406_560_243_904_84,
            -0.479_243_346_752_671_2,
            0.263_720_950_978_297_1,
        ],
        [0.026_856_245_972_066_504, 0.039_528_342_146_084_54],
        [-0.956_521_666_995_766_6, -0.007_693_363_029_275_586, 0.0],
        0.0,
    );
    let mut product = model.product.clone();
    product.push(term(0.091_469_289_467_340_62, "x", 2));
    let model = Model {
        product,
        minima: json!([[-0.956_521_666_995_766_6], [-0.007_693_363_029_275_586]]),
        crossings: json!([
            [-1.205_506_694_748_249_8],
            [-0.526_665_636_533_850_1],
            [-0.376_879_531_491_017_5],
            [1.274_430_458_715_774],
        ]),
        ..model
    };
    let output = golden_rule(
        &states("no-path", &model.file(), &[1.007_825_03], &[1000.0]),
        &[],
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let row = &report["results"][0];
    assert_eq!(row["status"], "refused", "{row}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("a well without a rate"), "{reason}");
}

/// The correlation function comes back in the real time, so its integral has no end.
#[test]
fn an_inverted_crossing_to_a_bound_product_keeps_the_rate_of_its_path() {
    let row = of_instanton(&spectators("bound-product", &[300.0]));
    assert_eq!(row["status"], "ok", "{row}");
    assert!(row.get("time_integral").is_none(), "{row}");
    assert_eq!(row["rate_per_s"], row["paths"][0]["rate_per_s"]);
}

/// A soft well and a line that crosses it on its steep side. The leading order has 0.21 times
/// the exact rate.
fn steep_soft_well() -> Model {
    Model {
        coordinates: json!(["x"]),
        reactant: vec![
            term(0.0411796544, "x", 2),
            term(0.0418627505, "x", 3),
            term(0.0240916756, "x", 4),
            term(0.0137793303, "x", 5),
            term(0.0046799505, "x", 6),
        ],
        product: vec![constant(-0.0062477659), term(-0.0201297862, "x", 1)],
        coupling: vec![constant(4e-4)],
        minima: json!([[0.0]]),
        crossings: json!([[-1.0523]]),
    }
}

/// `model` with a vibration in a second coordinate and `coupled`, a term of the reactant.
fn with_a_vibration(mut model: Model, coupled: Option<Value>) -> Model {
    let add = |points: &Value| -> Value {
        let points = points.as_array().unwrap().iter();
        points.map(|point| json!([point[0], 0.0])).collect()
    };
    model.coordinates = json!(["x", "y"]);
    model.reactant.push(term(0.02, "y", 2));
    model.reactant.extend(coupled);
    model.product.push(term(0.02, "y", 2));
    model.minima = add(&model.minima);
    model.crossings = add(&model.crossings);
    model
}

/// The integral over real time repairs the rate of the instanton, so the check of the instanton
/// says nothing about the row.
#[test]
fn a_rate_over_real_time_has_no_check_of_the_instanton() {
    let one = steep_soft_well().run("soft", &[1.0071927], &[526.3]);
    let one = &one["results"][0];
    let exact = number(one, "exact_rate_per_s");
    let two = with_a_vibration(steep_soft_well(), None).run("soft-two", &[1.0071927; 2], &[526.3]);
    let two = &two["results"][0];
    for row in [one, two] {
        let path = &row["paths"][0];
        assert!(
            (number(path, "rate_per_s") / exact - 0.2086).abs() < 1e-3,
            "{row}"
        );
        assert!(
            (number(row, "rate_per_s") / exact - 1.0).abs() < 0.05,
            "{row}"
        );
        assert_eq!(row["status"], "ok", "{row}");
        assert!(row["warning"].is_null(), "{row}");
        assert!(path["instanton_over_exact_on_line"].is_null(), "{row}");
    }
}

fn is_estimate(warning: &str) -> bool {
    warning.contains("no exact rate is known, so the error bar is an estimate and can be too small")
}

/// A second vibration that is the same in both states changes no rate. The instanton has no exact
/// one next to it any more, but the line to the hop has all of the distance.
#[test]
fn a_vibration_that_takes_no_part_leaves_the_error_bar() {
    let one = Model::shipped().run("alone-one", &[12.0], &[300.0]);
    let two = with_a_vibration(Model::shipped(), None).run("alone-two", &[12.0; 2], &[300.0]);
    let [one, two] = [&one, &two].map(|report| of_instanton(&report["results"][0]));
    assert!((number(&one, "rate_per_s") / number(&two, "rate_per_s") - 1.0).abs() < 1e-6);
    assert!(one["warning"].is_null(), "{one}");
    let [known, estimate] = [&one, &two].map(|row| number(row, "ln_rate_error"));
    assert!((known - estimate).abs() < 1e-3, "{known} and {estimate}");
    assert!(two["warning"].as_str().is_some_and(is_estimate), "{two}");
    assert_eq!(two["status"], "ok", "{two}");
}

/// `coefficient u^a v^b` for each entry.
fn plane(terms: &[(f64, i32, i32)]) -> Vec<Value> {
    let terms = terms.iter();
    terms
        .map(|(coefficient, u, v)| json!({"coefficient": coefficient, "powers": {"u": u, "v": v}}))
        .collect()
}

/// Two carbon masses in a well whose two vibrations are coupled by cubic and quartic terms. The
/// exact rates are from the levels of both states and the integral over real time to its first
/// decay.
fn coupled_vibrations() -> Model {
    Model {
        coordinates: json!(["u", "v"]),
        reactant: plane(&[
            (0.05924, 2, 0),
            (0.05298, 1, 1),
            (0.26779, 0, 2),
            (0.28157, 4, 0),
            (0.50355, 3, 1),
            (2.77049, 2, 2),
            (2.27603, 1, 3),
            (5.75246, 0, 4),
            (0.04731, 3, 0),
            (-0.05152, 2, 1),
            (-0.2319, 1, 2),
            (0.03713, 0, 3),
        ]),
        product: plane(&[
            (0.02298, 0, 0),
            (0.0594, 1, 0),
            (-0.01011, 0, 1),
            (0.00163, 2, 0),
            (0.01622, 1, 1),
            (0.04029, 0, 2),
            (0.07391, 4, 0),
            (0.13218, 3, 1),
            (0.72722, 2, 2),
            (0.59743, 1, 3),
            (1.50995, 0, 4),
            (-0.01184, 3, 0),
            (-0.00252, 2, 1),
            (0.28625, 1, 2),
            (-0.02102, 0, 3),
        ]),
        coupling: vec![constant(1e-5)],
        minima: json!([[0.0, 0.0]]),
        crossings: json!([[-0.295, 0.044]]),
    }
}

/// The instanton is 0.74 times the exact rate, and its error was below 1e-12 without an estimate.
#[test]
fn coupled_vibrations_have_the_rate_of_their_levels() {
    let report = coupled_vibrations().run("coupled", &[12.0; 2], &[385.8, 231.5]);
    let rows = report["results"].as_array().unwrap();
    for (row, exact) in rows.iter().zip([16.937, 15.796]) {
        let away = |row: &Value, key: &str| (number(row, key) - exact).abs();
        let error = number(row, "ln_rate_error");
        assert!(away(row, "ln_rate") < error && error < 0.02, "{row}");
        assert_eq!(row["status"], "ok", "{row}");
        let beside = &row["coupled_levels"];
        assert!(
            number(beside, "ln_instanton_rate_error") > away(beside, "ln_instanton_rate"),
            "{row}"
        );
        assert!(away(beside, "ln_instanton_rate") > 0.2, "{row}");
        let warning = beside["instanton_warning"].as_str().unwrap();
        assert!(
            is_estimate(warning) && !only_numerical(warning),
            "{warning}"
        );
        let largest = "the anharmonic part of the reactant beside the straight line to the hop";
        assert!(warning.contains(largest), "{warning}");
    }
}

/// Two hydrogen masses and a harmonic product. The exact rate is that of the first decay with the
/// levels of another program in two bases with other centres and frequencies. The return is that of
/// a wave packet on a grid, 0.65 of the start after 19.1 fs.
#[test]
fn a_correlation_function_that_comes_back_later_is_named() {
    let model = Model {
        coordinates: json!(["u", "v"]),
        reactant: plane(&[
            (0.04936, 2, 0),
            (0.08459, 0, 2),
            (0.02378, 1, 1),
            (0.00893, 3, 0),
            (0.00971, 2, 1),
            (0.03989, 4, 0),
            (0.04557, 2, 2),
            (0.02278, 0, 4),
        ]),
        product: plane(&[
            (0.06824, 0, 0),
            (-0.10897, 1, 0),
            (0.05031, 2, 0),
            (0.01281, 0, 1),
            (0.08475, 0, 2),
            (-0.00871, 1, 1),
        ]),
        coupling: vec![constant(4e-4)],
        minima: json!([[0.0, 0.0]]),
        crossings: json!([[0.577, -0.061]]),
    };
    let row = &model.run("coupled-return", &[1.00782503; 2], &[1000.0])["results"][0];
    let away = (number(row, "ln_rate") - 20.98682).abs();
    assert!(away < number(row, "ln_rate_error"), "{row}");
    assert_eq!(row["status"], "ok", "{row}");
    let beside = &row["coupled_levels"];
    assert!(
        (number(beside, "return_time_fs") - 19.0).abs() < 0.3,
        "{row}"
    );
    assert!((number(beside, "return_size") - 0.65).abs() < 0.02, "{row}");
    let warning = row["warning"].as_str().unwrap();
    let named = warning.contains("comes back to 0.6") && warning.contains("after 19 fs");
    assert!(
        named && warning.contains("the first pass only"),
        "{warning}"
    );
}

/// The product holds the system, so the correlation function of a cold reactant comes back before
/// it has died out. The row keeps the instanton and says why.
#[test]
fn a_correlation_function_that_does_not_die_out_leaves_the_instanton() {
    let report = coupled_vibrations().run("coupled-cold", &[12.0; 2], &[80.0]);
    let row = &report["results"][0];
    let beside = &row["coupled_levels"];
    assert!(beside["refusal"]["reason"].is_string(), "{row}");
    assert!(beside["ln_instanton_rate"].is_null(), "{row}");
    assert!(row["warning"].as_str().is_some_and(is_estimate), "{row}");
}

/// A light mass and two heavier ones, all three coupled. The exact rate is that of the levels of
/// another program in two bases with other centres and frequencies, which agree within 1e-5.
#[test]
fn three_coupled_vibrations_have_the_rate_of_their_levels() {
    let terms = |terms: &[(f64, i32, i32, i32)]| -> Vec<Value> {
        let own = |(own, u, v, w): &(f64, i32, i32, i32)| json!({"coefficient": own, "powers": {"u": u, "v": v, "w": w}});
        terms.iter().map(own).collect()
    };
    let model = Model {
        coordinates: json!(["u", "v", "w"]),
        reactant: terms(&[
            (0.08121, 2, 0, 0),
            (0.12691, 1, 1, 0),
            (-0.01315, 1, 0, 1),
            (0.49265, 0, 2, 0),
            (0.34321, 0, 1, 1),
            (0.11707, 0, 0, 2),
            (0.254, 4, 0, 0),
            (0.79385, 3, 1, 0),
            (-0.08226, 3, 0, 1),
            (3.70185, 2, 2, 0),
            (2.01827, 2, 1, 1),
            (0.73896, 2, 0, 2),
            (4.8155, 1, 3, 0),
            (2.85577, 1, 2, 1),
            (0.7967, 1, 1, 2),
            (-0.11858, 1, 0, 3),
            (9.34649, 0, 4, 0),
            (13.02267, 0, 3, 1),
            (8.97831, 0, 2, 2),
            (3.09465, 0, 1, 3),
            (0.5278, 0, 0, 4),
            (-0.04727, 3, 0, 0),
            (0.4599, 2, 1, 0),
            (0.28484, 2, 0, 1),
            (1.60812, 1, 2, 0),
            (0.76627, 1, 1, 1),
            (-0.10486, 1, 0, 2),
            (1.88869, 0, 3, 0),
            (1.9631, 0, 2, 1),
            (1.0185, 0, 1, 2),
            (0.25213, 0, 0, 3),
        ]),
        product: terms(&[
            (0.04469, 0, 0, 0),
            (0.01407, 1, 0, 0),
            (-0.1076, 0, 1, 0),
            (0.04066, 0, 0, 1),
            (0.05813, 2, 0, 0),
            (0.36674, 1, 1, 0),
            (0.09123, 1, 0, 1),
            (0.65321, 0, 2, 0),
            (0.35764, 0, 1, 1),
            (0.05211, 0, 0, 2),
        ]),
        coupling: terms(&[
            (1e-05, 0, 0, 0),
            (-4.054e-06, 1, 0, 0),
            (-6.221e-06, 0, 1, 0),
            (4.48e-07, 0, 0, 1),
        ]),
        minima: json!([[0.0, 0.0, 0.0]]),
        crossings: json!([[-0.187, 0.171, -0.356]]),
    };
    let row = &model.run("three-coupled", &[1.0078, 12.0, 2.0141], &[402.0])["results"][0];
    let away = |row: &Value, key: &str| (number(row, key) - 15.34067).abs();
    let error = number(row, "ln_rate_error");
    assert!(away(row, "ln_rate") < error && error < 0.02, "{row}");
    let beside = &row["coupled_levels"];
    assert!(
        (away(beside, "ln_instanton_rate") - 0.299).abs() < 0.002,
        "{row}"
    );
}

/// An inverted crossing of two coupled coordinates. The reference is from the same two bases.
#[test]
fn an_inverted_rate_of_coupled_vibrations_is_that_of_their_levels() {
    let model = Model {
        coordinates: json!(["u", "v"]),
        reactant: plane(&[
            (0.11606, 2, 0),
            (0.08191, 1, 1),
            (0.07812, 0, 2),
            (1.01865, 4, 0),
            (1.43785, 3, 1),
            (1.87868, 2, 2),
            (0.9678, 1, 3),
            (0.4615, 0, 4),
            (-0.36697, 3, 0),
            (-0.55775, 2, 1),
            (-0.28751, 1, 2),
            (-0.08918, 0, 3),
        ]),
        product: plane(&[
            (-0.02754, 0, 0),
            (0.08641, 1, 0),
            (0.14194, 0, 1),
            (0.21636, 2, 0),
            (-0.27102, 1, 1),
            (0.08487, 0, 2),
            (0.45336, 4, 0),
            (0.63992, 3, 1),
            (0.83611, 2, 2),
            (0.43072, 1, 3),
            (0.20539, 0, 4),
            (-0.16019, 3, 0),
            (-0.1889, 2, 1),
            (0.04649, 1, 2),
            (0.0182, 0, 3),
        ]),
        coupling: plane(&[(1e-05, 0, 0), (1.4754e-05, 1, 0), (-1.4367e-05, 0, 1)]),
        minima: json!([[0.0, 0.0]]),
        crossings: json!([[-0.055, 0.196]]),
    };
    let row = &model.run("two-inverted", &[12.0, 15.999], &[743.5])["results"][0];
    let away = (number(row, "ln_rate") - 19.43165).abs();
    let error = number(row, "ln_rate_error");
    assert!(away < error && error < 0.02, "{row}");
    let integral = number(&row["time_integral"], "rate_per_s").ln();
    let beside = number(&row["coupled_levels"], "ln_instanton_rate");
    assert!((beside - integral).abs() < 1e-9, "{row}");
}

/// The correlation function of the quadratic surfaces at the hop does not die out, so one part of
/// the estimate is not known. The error of the equations alone would say that the rate is right.
#[test]
fn a_row_without_a_part_of_the_estimate_has_no_error() {
    let model = Model {
        coordinates: json!(["u", "v"]),
        reactant: plane(&[
            (0.04616, 2, 0),
            (0.00305, 1, 1),
            (0.06701, 0, 2),
            (0.04831, 4, 0),
            (0.00639, 3, 1),
            (0.14048, 2, 2),
            (0.00928, 1, 3),
            (0.10182, 0, 4),
            (0.0062, 3, 0),
            (-0.01894, 2, 1),
            (-0.04431, 1, 2),
            (-0.02677, 0, 3),
        ]),
        product: plane(&[
            (0.06209, 0, 0),
            (0.07112, 1, 0),
            (0.12104, 0, 1),
            (0.04812, 2, 0),
            (0.04233, 1, 1),
            (0.07019, 0, 2),
        ]),
        coupling: plane(&[(1e-5, 0, 0), (7.45e-6, 1, 0), (-3.22e-6, 0, 1)]),
        minima: json!([[0.0, 0.0]]),
        crossings: json!([[-0.263, -0.345]]),
    };
    let row = &model.run("no-estimate", &[2.0141; 2], &[702.5])["results"][0];
    let beside = &row["coupled_levels"];
    assert_eq!(beside["instanton_status"], "approximate", "{row}");
    assert!(beside["ln_instanton_rate_error"].is_null(), "{row}");
    let warning = beside["instanton_warning"].as_str().unwrap();
    assert!(
        !only_numerical(warning) && !is_estimate(warning),
        "{warning}"
    );
    let missing = "the quadratic surfaces at the hop have no integral over the time that ends";
    assert!(warning.contains(missing), "{warning}");
}

/// Quadratic states whose product holds the system, so that the correlation function comes back
/// and the instanton keeps its rate. The ratios are those to a sum over the levels with numpy, up
/// to where the function has died out for the first time.
#[test]
fn an_inverted_rate_of_quadratic_states_is_checked_with_the_time_integral() {
    let model = |reactant: f64, product: [f64; 3], crossing: f64| Model {
        reactant: vec![term(reactant, "x", 2)],
        product: vec![
            constant(product[0]),
            term(product[1], "x", 1),
            term(product[2], "x", 2),
        ],
        coupling: vec![constant(1e-5)],
        minima: json!([[0.0]]),
        crossings: json!([[crossing]]),
        ..Model::shipped()
    };
    let far = [
        -0.000_270_311_950_3,
        0.017_109_493_458_1,
        0.021_604_209_958_9,
    ];
    let near = [
        -0.039_829_920_811_4,
        0.424_357_127_249_9,
        0.522_529_219_403_9,
    ];
    for (name, model, mass, ratio, status) in [
        (
            "quadratic-far",
            model(0.148_044_695_304_7, far, 0.018_264_110_6),
            2.0,
            2.054,
            "approximate",
        ),
        (
            "quadratic-near",
            model(0.113_656_658_862_4, near, 0.086_628_735_3),
            8.0,
            1.002,
            "ok",
        ),
    ] {
        let model = with_a_vibration(model, None);
        let row = &model.run(name, &[mass; 2], &[300.0])["results"][0];
        assert_eq!(row["known_rate"]["source"], "quadratic-states", "{row}");
        let own = &of_instanton(row);
        let over = number(own, "rate_per_s") / number(row, "rate_per_s");
        assert!((over - ratio).abs() < 2e-3, "{row}");
        let row = own;
        assert_eq!(row["status"], status, "{row}");
        let found = number(row, "harmonic_ratio_to_exact");
        assert!((found - ratio).abs() < 2e-3, "{row}");
        let more = number(row, "ln_rate_error") - found.ln().abs();
        assert!((0.0..0.01).contains(&more), "{row}");
        assert!(row["paths"][0]["instanton_over_exact_on_line"].is_null());
    }
}

/// The product holds the system, so the row keeps the instanton. It is 2.05 times the integral of
/// the quadratic states, and the small quartic term sends the row to the check on the line.
#[test]
fn an_instanton_in_the_rate_is_checked_on_the_line() {
    let model = Model {
        reactant: vec![term(0.148_044_695_304_7, "x", 2), term(1e-3, "x", 4)],
        product: vec![
            constant(-0.000_270_311_950_3),
            term(0.017_109_493_458_1, "x", 1),
            term(0.021_604_209_958_9, "x", 2),
        ],
        coupling: vec![constant(1e-5)],
        minima: json!([[0.0]]),
        crossings: json!([[0.018_264_110_6]]),
        ..Model::shipped()
    };
    let model = with_a_vibration(model, None);
    let row = &model.run("bound-line", &[2.0; 2], &[600.0])["results"][0];
    assert_eq!(row["status"], "approximate", "{row}");
    assert!(row.get("time_integral").is_none(), "{row}");
    let on_line = number(&row["paths"][0], "instanton_over_exact_on_line");
    assert!((on_line - 2.06).abs() < 0.05, "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("2.08 times the exact"), "{warning}");
    assert!(is_estimate(warning), "{warning}");
    let least = on_line.ln() * 0.999;
    assert!(number(row, "ln_rate_error") > least, "{row}");
}

/// The product has a well behind the crossing and is open only behind a barrier. The levels do not get
/// there, and at 150 K no instanton says so. The exact rate, from the flux of outgoing waves in both
/// coordinates, is 3.786e-16 per second, and that of the levels is 3.7e-26. The row has the exact one
/// unless the outgoing waves are switched off.
#[test]
fn the_levels_of_a_product_that_a_barrier_closes_have_no_known_error() {
    let model = Model {
        reactant: vec![
            term(0.097_109_049_962_881_78, "x", 2),
            term(0.020_268_821_792_537_976, "x", 4),
        ],
        product: vec![
            constant(0.115_642_568_068_292_43),
            term(-0.243_494_359_678_049_05, "x", 1),
            term(0.234_151_092_791_765_96, "x", 2),
            term(-0.065_428_896_466_601_06, "x", 3),
        ],
        coupling: vec![constant(1e-5)],
        minima: json!([[0.0]]),
        crossings: json!([[0.612_662_674_078_447_9]]),
        ..Model::shipped()
    };
    let mut both = with_a_vibration(model, None);
    both.product
        .push(json!({ "coefficient": 0.01, "powers": { "x": 1, "y": 2 } }));
    let masses = [1.399_869_622_360_485_6, 2.0];
    let config = states("levels-behind-a-barrier", &both.file(), &masses, &[150.0]);
    let first = |config: &Path| report(&golden_rule(config, &[]))["results"][0].clone();
    let row = first(&config);
    assert_eq!(row["status"], "ok", "{row}");
    let away = (number(&row, "rate_per_s") / 3.786e-16).ln();
    assert!(away.abs() < number(&row, "ln_rate_error"), "{away} {row}");

    without_outgoing_waves(&config);
    let row = first(&config);
    assert_eq!(row["status"], "approximate", "{row}");
    assert_eq!(
        row["coupled_levels"]["instanton_status"], "refused",
        "{row}"
    );
    assert!(row["ln_rate_error"].is_null(), "{row}");
    let warning = row["warning"].as_str().unwrap();
    let named =
        "a barrier of 33.7 kcal/mol above the lowest level of the reactant closes the product";
    assert!(warning.contains(named), "{warning}");
}

/// The well of the product next to the crossing is open only behind a barrier. The integral over
/// real time was 1.7e31 per second where the exact rate is 7e-3. The exact rates are sums over the
/// levels of the reactant with a power series for the product.
#[test]
fn a_product_that_a_barrier_closes_has_no_rate_over_real_time() {
    let closed = Model {
        reactant: vec![term(0.050_029_818_449_04, "x", 2)],
        product: vec![
            constant(0.534_467_103_843_38),
            term(-2.477_690_026_459_29, "x", 1),
            term(1.628_386_614_987_45, "x", 2),
            term(3.157_622_594_429_18, "x", 3),
        ],
        coupling: vec![constant(1e-5)],
        minima: json!([[0.0]]),
        crossings: json!([[0.405_962_035_882_1]]),
        ..Model::shipped()
    };
    let row = &closed.run("closed", &[1.007_192_7], &[526.29])["results"][0];
    assert_eq!(row["status"], "refused", "{row}");
    assert!(row["rate_per_s"].is_null(), "{row}");
    assert!(row["time_integral"]["rate_per_s"].is_null(), "{row}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("closes the product"), "{reason}");

    let mut open = closed;
    open.product = vec![
        constant(-0.093_716_154_321_42),
        term(-0.009_788_363_364_13, "x", 1),
        term(0.151_489_943_370_81, "x", 2),
        term(0.107_624_060_337_80, "x", 3),
    ];
    open.reactant = vec![term(0.040_617_466_243_42, "x", 2)];
    open.crossings = json!([[0.729_722_656_568_38]]);
    let row = &open.run("open", &[1.007_192_7], &[526.29])["results"][0];
    assert_eq!(row["status"], "refused", "{row}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("times the exact one"), "{reason}");
    let log_exact = number(row, "exact_rate_per_s").log10();
    assert!((log_exact - 5.67).abs() < 0.01, "{row}");
}

#[test]
fn a_crossing_below_that_of_the_file_is_named() {
    let mut model = Model::shipped();
    model.reactant = vec![term(0.1, "x", 2)];
    model.product = vec![constant(0.02), term(0.03, "x", 1)];
    model.coupling = vec![constant(2e-4)];
    for (crossing, status, lower) in [(0.62, "refused", true), (-0.32, "ok", false)] {
        model.crossings = json!([[crossing]]);
        let row = &model.run(&format!("lower-{lower}"), &[12.0], &[600.0])["results"][0];
        assert_eq!(row["status"], status, "{row}");
        let warning = row["warning"].as_str().unwrap_or_default();
        assert_eq!(warning.contains("also cross at 6.49"), lower, "{warning}");
    }
}

/// Rounding leaves a coupling of 0 or of 1e-26 at the hop, and neither is a rate. The outgoing waves
/// have the coupling at every place.
#[test]
fn a_coupling_that_vanishes_at_the_crossing_has_the_exact_rate() {
    for power in [1, 2] {
        let mut model = Model::shipped();
        model.coordinates = json!(["x", "y"]);
        model.reactant = vec![term(0.1, "x", 2), term(0.1, "y", 2)];
        model.product = vec![constant(0.06), term(-0.04, "x", 1), term(0.1, "y", 2)];
        model.coupling = vec![term(1e-3, "y", power)];
        model.minima = json!([[0.0, 0.0]]);
        model.crossings = json!([[0.6, 0.1]]);
        let name = format!("vanishing-{power}");
        let config = states(&name, &model.file(), &[12.0, 1.0], &[600.0]);
        let output = golden_rule(&config, &[]);
        assert_eq!(output.status.code(), Some(0));
        let row = &report(&output)["results"][0];
        assert!(row["refusal"].is_null(), "{row}");
        has_no_coupling_at_the_hop(row);
        if power == 1 {
            let exact = exact_rate_beside_a_line(0.1, 1.0, 600.0);
            let away = number(row, "ln_rate") - exact.ln();
            assert!(away.abs() < number(row, "ln_rate_error"), "{exact}: {row}");
        }
    }
}

fn has_no_coupling_at_the_hop(row: &Value) {
    assert_eq!(row["known_rate"]["source"], "outgoing-waves", "{row}");
    let instanton = &row["known_rate"]["instanton"];
    assert!(instanton["ln_rate"].is_null(), "{row}");
    let reason = instanton["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("over the width of the reactant"),
        "{reason}"
    );
}

/// The exact rate with the coupling `1e-3 y` and an energy `stiffness y^2` in both states, from
/// one coordinate. A quantum `w` of `y` goes in or out: the rate is `1e-6 / (2 m w)` times the sum
/// of `n + 1` times the rate to a product `w` higher and `n` times that to one `w` lower, with the
/// mean `n` of the quanta.
fn exact_rate_beside_a_line(stiffness: f64, mass: f64, temperature: f64) -> f64 {
    const AMU: f64 = 1_822.888_486;
    const HARTREE_IN_KELVIN: f64 = 315_775.024_8;
    let quantum = (2.0 * stiffness / (mass * AMU)).sqrt();
    let mean = 1.0 / (quantum * HARTREE_IN_KELVIN / temperature).exp_m1();
    let rate = |change: f64| {
        let mut model = Model::shipped();
        model.reactant = vec![term(0.1, "x", 2)];
        model.product = vec![constant(0.06 + change), term(-0.04, "x", 1)];
        model.coupling = vec![constant(1.0)];
        model.minima = json!([[0.0]]);
        model.crossings = json!([[-0.2 + (0.04 + 10.0 * (0.06 + change)).sqrt()]]);
        let name = format!("one-quantum-{change}-{temperature}");
        let report = model.run(&name, &[12.0], &[temperature]);
        number(&report["results"][0], "exact_rate_per_s")
    };
    1e-6 / (2.0 * mass * AMU * quantum) * ((mean + 1.0) * rate(quantum) + mean * rate(-quantum))
}

/// The coupling is zero in a plane that is tilted against the coordinates. Rounding then leaves
/// exactly zero on one mesh and 1e-19 on another one, which is no change of the path. The instanton
/// is refused for the coupling then, and the row has the exact rate.
#[test]
fn a_coupling_that_vanishes_in_a_tilted_plane_has_the_exact_rate() {
    let exact = [600.0, 300.0].map(|own| exact_rate_beside_a_line(0.13, 12.0, own).ln());
    let mixed = |coefficient: f64| json!({"coefficient": coefficient, "powers": {"x": 1, "y": 1}});
    for tilt in [0.0457_f64, 0.0971, 0.2513, 0.3027] {
        let (sin, cos) = tilt.sin_cos();
        let shift = 0.1;
        // `0.13 (across - shift)^2` with `across = cos y - sin x`.
        let across = [
            term(0.13 * sin * sin, "x", 2),
            term(0.13 * cos * cos, "y", 2),
            term(0.26 * shift * sin, "x", 1),
            term(-0.26 * shift * cos, "y", 1),
            mixed(-0.26 * sin * cos),
            constant(0.13 * shift * shift),
        ];
        let mut model = Model::shipped();
        model.coordinates = json!(["x", "y"]);
        model.reactant = across.to_vec();
        model.reactant.extend([
            term(0.1 * cos * cos, "x", 2),
            term(0.1 * sin * sin, "y", 2),
            mixed(0.2 * sin * cos),
        ]);
        model.product = across.to_vec();
        model.product.extend([
            constant(0.06),
            term(-0.04 * cos, "x", 1),
            term(-0.04 * sin, "y", 1),
        ]);
        model.coupling = vec![
            term(-1e-3 * sin, "x", 1),
            term(1e-3 * cos, "y", 1),
            constant(-1e-3 * shift),
        ];
        let at = |along: f64, across: f64| {
            json!([[along * cos - across * sin, along * sin + across * cos]])
        };
        model.minima = at(0.0, shift);
        model.crossings = at(0.6, shift + 0.1);
        let config = states(
            &format!("tilted-{tilt}"),
            &model.file(),
            &[12.0, 12.0],
            &[600.0, 300.0],
        );
        let report = report(&golden_rule(&config, &[]));
        for (row, exact) in report["results"].as_array().unwrap().iter().zip(exact) {
            has_no_coupling_at_the_hop(row);
            let away = number(row, "ln_rate") - exact;
            assert!(away.abs() < number(row, "ln_rate_error"), "{exact}: {row}");
        }
    }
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
    // The levels of this product are far apart, so the rate is not that of a sum over them.
    let hot = &model.run("stiff-product-hot", &[12.0], &[300.0])["results"][0];
    assert_eq!(hot["status"], "approximate", "{hot}");
    assert!(hot["refusal"].is_null(), "{hot}");
}

/// A stiff well with a second coordinate that takes no part. Steepest descent fails for a crossing
/// 0.05 quanta above the bottom and holds for one 3 quanta above it. The first ratio is that of
/// the exact rate in one coordinate, which is the rate of the row.
#[test]
fn a_crossing_low_in_a_well_of_two_coordinates_has_the_rate_of_one() {
    let model = |stretch: f64, height: f64, slope: f64, crossing: f64| Model {
        coordinates: json!(["x", "y"]),
        reactant: vec![term(stretch, "x", 2), term(0.0030511858799175825, "y", 2)],
        product: vec![
            constant(height),
            term(slope, "x", 1),
            term(0.0030511858799175825, "y", 2),
        ],
        coupling: vec![constant(1e-4)],
        minima: json!([[0.0, 0.0]]),
        crossings: json!([[crossing, 0.0]]),
    };
    let stretch = 0.17162920574536403;
    let low = model(
        stretch,
        0.0013669005,
        -0.010830513541562583,
        0.06310414066491205,
    );
    let row = &low.run("low-crossing", &[1.00783; 2], &[300.0])["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    assert!(row["warning"].is_null(), "{row}");
    let known = &row["known_rate"];
    assert_eq!(known["source"], "one-coordinate", "{row}");
    let instanton = &known["instanton"];
    assert_eq!(instanton["status"], "approximate", "{row}");
    let ratio = number(instanton, "rate_per_s") / number(row, "rate_per_s");
    assert!((ratio - 9.064).abs() < 0.01, "{row}");
    let on_line = |row: &Value| number(&row["paths"][0], "instanton_over_exact_on_line");
    assert!((on_line(row) - 9.064).abs() < 0.01, "{row}");
    let warning = instanton["warning"].as_str().unwrap();
    assert!(warning.contains("9.06 times the exact"), "{warning}");

    // The product has half the slope of the reactant at the crossing, downwards.
    let place = (6.0_f64 * 0.0136690 / stretch).sqrt() * std::f64::consts::FRAC_1_SQRT_2;
    let slope = -stretch * place;
    let high = model(
        stretch,
        stretch * place * place - slope * place,
        slope,
        place,
    );
    let row = &high.run("high-crossing", &[1.00783; 2], &[300.0])["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    let ratio = number(row, "harmonic_ratio_to_exact");
    assert!((ratio - 1.029).abs() < 0.005, "{row}");
    assert!(row["warning"].is_null(), "{row}");
}

/// Two coordinates whose product is open behind a well of its own. The levels of the reactant are
/// far above the pass, and still a part of the system comes back.
fn open_behind_a_well() -> Model {
    let mixed = |coefficient: f64, x: i32, y: i32| json!({"coefficient": coefficient, "powers": {"x": x, "y": y}});
    Model {
        coordinates: json!(["x", "y"]),
        reactant: vec![
            term(1.6562542175859536, "x", 2),
            term(0.9552356455468405, "x", 4),
            term(0.04628543608041675, "y", 2),
        ],
        product: vec![
            constant(0.01421930283967535),
            term(-0.07746062882664681, "x", 1),
            term(0.05912804084220163, "x", 2),
            term(-0.01143543698187077, "x", 3),
            term(0.04628543608041675, "y", 2),
            mixed(-0.08336689053014608, 1, 1),
            term(0.02015461924855508, "y", 1),
            mixed(0.015438519184222779, 2, 2),
        ],
        coupling: vec![constant(1e-05)],
        minima: json!([[0.0, 0.0]]),
        crossings: json!([[0.0730704679105127, 0.0]]),
    }
}

const MASSES_BEHIND_A_WELL: [f64; 2] = [14.173106160684275, 1.591101633550407];

/// The exact rate is that of a separate program, which follows the packets `D |n>` in the product
/// over the time on a grid in the axes of the file.
#[test]
fn an_open_product_that_sends_a_part_back_has_the_exact_rate() {
    let model = open_behind_a_well();
    let report = model.run("waves-back", &MASSES_BEHIND_A_WELL, &[300.0]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["known_rate"]["source"], "outgoing-waves", "{row}");
    assert!((number(row, "ln_rate") - 18.8321).abs() < 1e-3, "{row}");
    let error = number(row, "ln_rate_error");
    assert!((1e-3..0.01).contains(&error), "{row}");
    let instanton = number(&row["known_rate"]["instanton"], "rate_per_s");
    assert!(instanton / number(row, "rate_per_s") > 1.2, "{row}");
    assert!(row["outgoing_waves"]["refusal"].is_null(), "{row}");
}

/// A third vibration that is the same in both states changes nothing.
#[test]
fn a_vibration_of_its_own_leaves_the_rate_of_the_outgoing_waves() {
    let mut model = open_behind_a_well();
    model.coordinates = json!(["x", "y", "z"]);
    for state in [&mut model.reactant, &mut model.product] {
        state.push(term(0.02, "z", 2));
    }
    model.minima = json!([[0.0, 0.0, 0.0]]);
    model.crossings = json!([[0.0730704679105127, 0.0, 0.0]]);
    let [x, y] = MASSES_BEHIND_A_WELL;
    let report = model.run("waves-beside", &[x, y, 2.0], &[300.0]);
    let row = &report["results"][0];
    assert_eq!(row["known_rate"]["source"], "outgoing-waves", "{row}");
    assert!((number(row, "ln_rate") - 18.8321).abs() < 1e-3, "{row}");
}

fn without_outgoing_waves(config: &Path) {
    let text = std::fs::read_to_string(config).unwrap();
    let text = text.replace("[model.states]", "outgoing_waves = false\n[model.states]");
    std::fs::write(config, text).unwrap();
}

/// Without the outgoing waves the row has the instanton, and says what nothing has looked at.
#[test]
fn outgoing_waves_can_be_switched_off() {
    let model = open_behind_a_well();
    let config = states("waves-off", &model.file(), &MASSES_BEHIND_A_WELL, &[300.0]);
    without_outgoing_waves(&config);
    let row = &report(&golden_rule(&config, &[]))["results"][0];
    assert!(row["known_rate"].is_null(), "{row}");
    assert!(row["outgoing_waves"].is_null(), "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("outgoing_waves is off"), "{warning}");
}

/// The shipped states with a second vibration, turned by 35 degrees in mass-weighted coordinates.
/// Every term is coupled then, and the rate is that of the one coordinate.
#[test]
fn turned_states_have_the_exact_rate_of_their_one_coordinate() {
    let own = Model::shipped().run("waves-one", &[12.0], &[600.0, 300.0]);
    let (sin, cos) = 35.0_f64.to_radians().sin_cos();
    let turned = |terms: &[Value], stretch: f64| -> Vec<Value> {
        // `x = cos u - sin v / 2` and `y = sin u + cos v / 2` for masses of 12 and 3.
        let mut powers = std::collections::BTreeMap::<(i32, i32), f64>::new();
        let parts = terms.iter().map(|term| {
            let power = term["powers"]["x"].as_i64().unwrap_or(0) as i32;
            (number(term, "coefficient"), [cos, -0.5 * sin], power)
        });
        for (coefficient, [u, v], power) in parts.chain([(stretch, [sin, 0.5 * cos], 2)]) {
            let mut ways = 1.0;
            for k in 0..=power {
                *powers.entry((power - k, k)).or_default() +=
                    coefficient * ways * u.powi(power - k) * v.powi(k);
                ways *= f64::from(power - k) / f64::from(k + 1);
            }
        }
        let term = |((i, j), coefficient): ((i32, i32), f64)| {
            let mut powers = json!({"u": i, "v": j});
            powers
                .as_object_mut()
                .unwrap()
                .retain(|_, power| *power != 0);
            json!({"coefficient": coefficient, "powers": powers})
        };
        powers.into_iter().map(term).collect()
    };
    let one = Model::shipped();
    let place = |x: f64| json!([[cos * x, -2.0 * sin * x]]);
    let two = Model {
        coordinates: json!(["u", "v"]),
        reactant: turned(&one.reactant, 0.1),
        product: turned(&one.product, 0.1),
        coupling: turned(&one.coupling, 0.0),
        minima: place(0.0),
        crossings: place(0.45),
    };
    let two = two.run("waves-turned", &[12.0, 3.0], &[600.0, 300.0]);
    let rows = |report: &Value| report["results"].as_array().unwrap().clone();
    for (own, row) in rows(&own).iter().zip(rows(&two)) {
        assert_eq!(row["known_rate"]["source"], "outgoing-waves", "{row}");
        let away = (number(&row, "rate_per_s") / number(own, "exact_rate_per_s")).ln();
        assert!(away.abs() < number(&row, "ln_rate_error"), "{away} {row}");
    }
}

/// A product of powers of two coordinates.
fn mixed(coefficient: f64, own: [&str; 2], powers: [i32; 2]) -> Value {
    json!({"coefficient": coefficient, "powers": {own[0]: powers[0], own[1]: powers[1]}})
}

/// The second well of the reactant lies behind the first one, seen from the crossing.
fn two_wells_behind_each_other() -> Model {
    Model {
        coordinates: json!(["x", "y"]),
        reactant: vec![
            term(0.4732431518019925, "x", 2),
            term(0.8071041072535756, "x", 3),
            term(0.35203060579171036, "x", 4),
            term(0.14598792527187812, "y", 2),
            mixed(-0.021395743316994325, ["x", "y"], [1, 1]),
        ],
        product: vec![
            constant(0.01913162741067386),
            term(-0.09250049880511871, "x", 1),
            term(0.12150502668007407, "x", 2),
            term(-0.0444990782334745, "x", 3),
            term(0.14598792527187812, "y", 2),
            mixed(-0.08321368270956433, ["x", "y"], [1, 1]),
            term(0.030104257084554425, "y", 1),
            mixed(0.14943489048131942, ["x", "y"], [2, 2]),
        ],
        coupling: vec![constant(1e-05)],
        minima: json!([[0.0, 0.0], [-1.1208209264682254, -0.08213280927984179]]),
        crossings: json!([[0.1264452914716721, 0.0]]),
    }
}

/// Two more wells of the reactant to both sides of the way out. Their levels hardly reach the product.
fn three_wells_side_by_side() -> Model {
    Model {
        coordinates: json!(["x", "y"]),
        reactant: vec![
            term(0.15768724258730965, "x", 2),
            term(0.007598213135664464, "x", 4),
            mixed(0.016794876470829036, ["x", "y"], [1, 1]),
            term(0.2507955861121125, "y", 2),
            term(-0.3483272029334896, "y", 4),
            term(0.12094694546301722, "y", 6),
        ],
        product: vec![
            constant(0.022187398114252785),
            term(-0.03505174510191899, "x", 1),
            term(0.01871686488202237, "x", 2),
            term(-0.0029906786439243462, "x", 3),
            term(0.2507955861121125, "y", 2),
            mixed(0.08172093319636732, ["x", "y"], [1, 1]),
            term(-0.004028165450066836, "y", 1),
            mixed(0.06719655228342682, ["x", "y"], [2, 2]),
        ],
        coupling: vec![constant(1e-05)],
        minima: json!([
            [0.0, 0.0],
            [-0.06390778711917211, 1.2005338896900812],
            [0.06390778711917211, -1.2005338896900812]
        ]),
        crossings: json!([[0.2917741740045592, 0.0]]),
    }
}

/// Two wells of the reactant with three coupled coordinates.
fn two_wells_in_three_coordinates() -> Model {
    Model {
        coordinates: json!(["x", "y", "z"]),
        reactant: vec![
            term(0.08218108404596729, "x", 2),
            term(0.09400534160033495, "x", 3),
            term(0.028517575470718107, "x", 4),
            mixed(0.120681113283423, ["y", "z"], [1, 1]),
            term(0.21092741878555465, "y", 2),
            mixed(0.059215839684037465, ["x", "y"], [1, 1]),
            term(0.20977729214170598, "z", 2),
            mixed(0.0025125840529745995, ["x", "z"], [1, 1]),
        ],
        product: vec![
            constant(0.026965814381399174),
            term(-0.05062799466553755, "x", 1),
            term(0.03068430419371513, "x", 2),
            term(-0.005222494075484998, "x", 3),
            term(0.21092741878555465, "y", 2),
            mixed(0.03683386272165772, ["x", "y"], [1, 1]),
            term(-0.03548971429915911, "y", 1),
            mixed(0.026164674200594575, ["x", "y"], [2, 2]),
            term(0.20977729214170598, "z", 2),
            mixed(-0.15363857923254456, ["x", "z"], [1, 1]),
            term(0.0025536705179225586, "z", 1),
            mixed(0.06917614542672008, ["x", "z"], [2, 2]),
        ],
        coupling: vec![constant(1e-05)],
        minima: json!([
            [0.0, 0.0, 0.0],
            [
                -1.6420934131588734,
                0.24810318538329257,
                -0.06153066100305816
            ]
        ]),
        crossings: json!([[0.3361099281896852, 0.0, 0.0]]),
    }
}

/// The levels of all wells feed the waves in one calculation. The exact rates are those of a separate
/// program on a grid, which takes the levels of all wells too.
#[test]
fn several_wells_have_the_exact_rate_from_one_calculation() {
    let cases = [
        (
            "waves-two-wells",
            two_wells_behind_each_other(),
            vec![4.684353305583264, 3.8669254190436],
            17.3947,
        ),
        (
            "waves-three-wells",
            three_wells_side_by_side(),
            vec![7.053460444700577, 7.409771590454091],
            9.4333,
        ),
        (
            "waves-wells-of-three",
            two_wells_in_three_coordinates(),
            vec![7.661066600640502, 4.893881201084631, 5.547221493183909],
            10.9025,
        ),
    ];
    for (name, model, masses, exact) in cases {
        let row = &model.run(name, &masses, &[300.0])["results"][0];
        assert_eq!(row["status"], "ok", "{name} {row}");
        assert_eq!(
            row["known_rate"]["source"], "outgoing-waves",
            "{name} {row}"
        );
        let away = (number(row, "ln_rate") - exact).abs();
        assert!(away < number(row, "ln_rate_error"), "{name} {away} {row}");
        assert!(number(row, "ln_rate_error") < 0.01, "{name} {row}");
    }
}

/// The first well in the file can be the higher one.
#[test]
fn the_order_of_the_wells_changes_no_rate_from_the_outgoing_waves() {
    let masses = [4.684353305583264, 3.8669254190436];
    let mut model = two_wells_behind_each_other();
    let rate = |name: &str, model: &Model| {
        let row = model.run(name, &masses, &[300.0])["results"][0].clone();
        assert_eq!(row["known_rate"]["source"], "outgoing-waves", "{row}");
        number(&row, "ln_rate")
    };
    let own = rate("waves-wells", &model);
    model.minima.as_array_mut().unwrap().reverse();
    assert!((rate("waves-wells-reversed", &model) - own).abs() < 1e-9);
}

/// Three coupled coordinates whose product turns up again behind the crossing. It has a way out.
fn three_that_turn_up_again() -> Model {
    Model {
        coordinates: json!(["x", "y", "z"]),
        reactant: vec![
            term(0.030100793924321915, "x", 2),
            term(0.004576634758438668, "x", 4),
            term(0.06530826595067207, "y", 2),
            mixed(0.03168954927468188, ["x", "y"], [1, 1]),
            term(0.05933194890230445, "z", 2),
            mixed(0.019339423939966495, ["x", "z"], [1, 1]),
            mixed(-0.009589986263578806, ["y", "z"], [1, 1]),
        ],
        product: vec![
            constant(0.1192154373333689),
            term(-0.17540345404014107, "x", 1),
            term(0.08376076825241198, "x", 2),
            term(-0.012672366391342199, "x", 3),
            term(0.06530826595067207, "y", 2),
            mixed(0.01725469662830838, ["x", "y"], [1, 1]),
            term(0.006109715695633428, "y", 1),
            mixed(0.05199944693964723, ["x", "y"], [2, 2]),
            term(0.05933194890230445, "z", 2),
            mixed(-0.012452149644067703, ["x", "z"], [1, 1]),
            term(-0.003792560307686864, "z", 1),
            mixed(0.009687297650038486, ["x", "z"], [2, 2]),
        ],
        coupling: vec![constant(1e-05)],
        minima: json!([[0.0, 0.0, 0.0]]),
        crossings: json!([[0.8395890065163981, 0.0, 0.0]]),
    }
}

const MASSES_OF_THREE: [f64; 3] = [3.036992351229932, 3.0271683583421933, 1.3145298606513802];

/// The exact rate is that of a separate program on a grid. The one of the first pass is 1.33 times it.
#[test]
fn three_coordinates_that_send_a_part_back_have_the_exact_rate() {
    let model = three_that_turn_up_again();
    let report = model.run("three-waves", &MASSES_OF_THREE, &[300.0]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["known_rate"]["source"], "outgoing-waves", "{row}");
    assert!((number(row, "ln_rate") - 2.3759).abs() < 1e-3, "{row}");
    assert!(
        (1e-3..0.01).contains(&number(row, "ln_rate_error")),
        "{row}"
    );
}

/// Without the outgoing waves nothing shows how far the rate is off, and the row says that a part of
/// the system comes back.
#[test]
fn an_open_product_in_three_coordinates_that_turns_up_again_is_marked() {
    let first_pass = |name: &str, model: &Model| {
        let config = states(name, &model.file(), &MASSES_OF_THREE, &[300.0]);
        without_outgoing_waves(&config);
        report(&golden_rule(&config, &[]))["results"][0].clone()
    };
    let mut model = three_that_turn_up_again();
    let row = &first_pass("three-come-back", &model);
    assert_eq!(row["status"], "approximate", "{row}");
    assert!(row["ln_rate_error"].is_null(), "{row}");
    assert!((number(row, "ln_rate") - 2.3759) > 0.2, "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("turns up again behind the crossing"),
        "{warning}"
    );

    // Without the terms that bring the product up again it falls for good.
    let falls =
        |own: &Value| !["{\"x\":2}", "{\"x\":3}"].contains(&own["powers"].to_string().as_str());
    model.product.retain(falls);
    let warning = &first_pass("three-fall", &model)["warning"];
    let warning = warning.as_str().unwrap_or_default();
    assert!(!warning.contains("turns up again behind"), "{warning}");
}

/// A product that holds the system has no way out, so the row keeps what it had.
#[test]
fn a_product_without_a_way_out_has_no_outgoing_waves() {
    let mut model = open_behind_a_well();
    model.product.push(term(0.5, "x", 4));
    let report = model.run("waves-bound", &MASSES_BEHIND_A_WELL, &[300.0]);
    let row = &report["results"][0];
    assert_ne!(row["known_rate"]["source"], "outgoing-waves", "{row}");
    let reason = row["outgoing_waves"]["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("no way out"), "{reason}");
}

/// Two coupled coordinates and quadratic states. The rate is that of the first pass from the levels
/// of both states on a grid in two coordinates, by a program of its own.
#[test]
fn coupled_quadratic_states_have_the_rate_of_their_first_pass() {
    let mixed = |coefficient: f64| json!({"coefficient": coefficient, "powers": {"x": 1, "y": 1}});
    let model = Model {
        coordinates: json!(["x", "y"]),
        reactant: vec![
            term(0.2320762705071706, "x", 2),
            term(0.17134570514836353, "y", 2),
            mixed(0.03361443525102352),
        ],
        product: vec![
            constant(0.025607225155915216),
            term(-0.11178611477864292, "x", 1),
            term(0.07260120762182988, "y", 1),
            term(0.23273850120302808, "x", 2),
            term(0.15902432195289506, "y", 2),
            mixed(-0.08645932000543248),
        ],
        coupling: vec![constant(4e-4)],
        minima: json!([[0.0, 0.0]]),
        crossings: json!([[0.16139887143307424, -0.13805503474284295]]),
    };
    let row = &model.run("coupled-quadratic", &[2.01410178, 12.0], &[1000.0])["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["known_rate"]["source"], "quadratic-states", "{row}");
    let ratio = number(row, "rate_per_s") / 1.3427e11;
    assert!((ratio - 1.0).abs() < 0.02, "{row}");
}

/// Three wells of deuterium and a product that is bound. The ratios are those of a sum over the
/// levels of a program of its own.
#[test]
fn a_rate_into_a_bound_product_is_that_of_its_levels() {
    let model = Model {
        coordinates: json!(["x"]),
        reactant: vec![
            constant(0.0031716700760478517),
            term(-0.0013822283381530747, "x", 1),
            term(0.05237296787006452, "x", 2),
            term(-0.07783384625857004, "x", 4),
            term(0.02831513169966227, "x", 6),
        ],
        product: vec![
            constant(-0.004013061087553821),
            term(-0.020729748258687328, "x", 1),
            term(0.02271627163766085, "x", 2),
        ],
        coupling: vec![constant(4e-4)],
        minima: json!([
            [1.18142663027188],
            [0.013202849212543919],
            [-1.1752215233934853]
        ]),
        crossings: json!([
            [-1.5678167858869565],
            [-0.5204675403110268],
            [1.1100785889516973],
            [1.3475289007270863]
        ]),
    };
    let row = &model.run("three-wells-bound", &[2.01410178], &[300.0])["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    let known = &row["known_rate"];
    assert_eq!(known["source"], "levels", "{row}");
    let instanton = &known["instanton"];
    assert_eq!(instanton["status"], "approximate", "{row}");
    let ratio = number(instanton, "rate_per_s") / number(row, "rate_per_s");
    assert!((ratio - 2.04).abs() < 0.02, "{row}");
    let error = 1.1_f64.ln() + (2.110_f64 / 2.026).ln();
    assert!((number(row, "ln_rate_error") - error).abs() < 0.01, "{row}");
    assert!(row["exact_rate_per_s"].is_null(), "{row}");
    let ratios = row["level_average"]["ratios"].as_array().unwrap();
    for (ratio, own) in ratios.iter().zip([2.03, 2.04, 2.11]) {
        assert!((ratio.as_f64().unwrap() - own).abs() < 0.02, "{row}");
    }
    let warning = instanton["warning"].as_str().unwrap();
    assert!(
        warning.contains("2.11 times the golden-rule sum"),
        "{warning}"
    );
    assert!(
        (number(instanton, "ln_rate_error") - 2.11_f64.ln()).abs() < 0.01,
        "{row}"
    );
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
