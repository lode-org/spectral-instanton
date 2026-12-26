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
    minimum: Value,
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
            minimum: json!([0.1]),
            crossings: json!([[0.45]]),
        }
    }

    fn file(&self) -> Value {
        json!({
            "coordinates": self.coordinates,
            "states": [
                {"name": "b", "energy_hartree": self.product},
                {"name": "a", "energy_hartree": self.reactant, "minima_bohr": [self.minimum]},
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

/// Another vibration that is the same in both states takes no part.
#[test]
fn a_second_coordinate_that_does_not_change_leaves_the_rate() {
    let one = Model::shipped();
    let own = one.run("one-coordinate", &[12.0], &[600.0, 300.0]);
    let mut two = Model::shipped();
    two.coordinates = json!(["x", "y"]);
    two.reactant.push(term(0.1, "y", 2));
    two.product.push(term(0.1, "y", 2));
    two.minimum = json!([0.0, 0.1]);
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
    model.minimum = json!([0.0, 0.0]);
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
