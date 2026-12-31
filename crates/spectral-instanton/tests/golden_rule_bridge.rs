//! `golden-rule` for two states that couple only through a third one.
//!
//! The exact rates are decay rates of the levels of the reactant with all three states and both
//! couplings to all orders, on a grid with an absorbing end.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Value};

const SHIPPED: &str = include_str!("../examples/config/golden-rule-bridge.toml");
const STATES: &str = include_str!("../testdata/model_well_bridge_and_line.json");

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

fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("golden-bridge-{name}"));
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

/// The shipped example with a change of its states and of its text.
fn shipped(name: &str, change: impl Fn(&mut Value), text: &[(&str, &str)]) -> PathBuf {
    let folder = folder(name);
    let mut states: Value = serde_json::from_str(STATES).unwrap();
    change(&mut states);
    std::fs::write(folder.join("states.json"), states.to_string()).unwrap();
    let mut config = SHIPPED.replace(
        "../../testdata/model_well_bridge_and_line.json",
        "states.json",
    );
    for (from, to) in text {
        assert!(config.contains(from), "{from}");
        config = config.replace(from, to);
    }
    let path = folder.join("config.toml");
    std::fs::write(&path, config).unwrap();
    path
}

fn assert_holds(row: &Value, exact: f64) {
    let [low, high] = [0, 1].map(|end| row["ln_rate_range"][end].as_f64().expect("a range"));
    assert!((low..=high).contains(&exact.ln()), "{exact}: {row:#}");
    let error = number(row, "ln_rate_error");
    assert!(
        (number(row, "ln_rate") - exact.ln()).abs() <= error,
        "{row:#}"
    );
}

#[test]
fn the_error_of_the_shipped_example_has_the_exact_rate() {
    let config =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/config/golden-rule-bridge.toml");
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["model"], "bridge");
    assert!((number(&report["bridge"], "bridge_above_crossing_kcal_mol") - 10.793).abs() < 1e-3);
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for (row, exact) in rows.iter().zip([4.801_138e-2, 2.442_2e-5]) {
        assert_eq!(row["status"], "ok", "{row:#}");
        assert_holds(row, exact);
        assert!(number(row, "ln_rate_error") < 0.1, "{row:#}");
        // The direct coupling with this rate is close to D_RB D_BP / gap = 5.10 cm^-1.
        assert!(
            (number(row, "effective_coupling_cm1") - 5.1).abs() < 0.8,
            "{row:#}"
        );
    }
}

/// The bridge 16 kcal/mol lower, so that it is below the crossing.
#[test]
fn a_populated_bridge_ends_approximate_with_a_rate() {
    let config = shipped(
        "populated",
        |states| states["states"][1]["energy_hartree"][0]["coefficient"] = json!(0.0317),
        &[("300.0, 200.0", "600.0, 300.0")],
    );
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    for (row, exact) in (report["results"].as_array().unwrap().iter()).zip([1.019_608e6, 67.2899]) {
        assert_eq!(row["status"], "approximate", "{row:#}");
        assert!(row["warning"].is_string() && row["refusal"].is_null());
        assert_holds(row, exact);
        assert!(number(row, "ln_rate_error") > 0.5, "{row:#}");
        assert!(number(row, "first_step_rate_per_s") >= number(row, "two_step_rate_per_s"));
    }
}

#[test]
fn a_stronger_coupling_makes_the_rate_and_its_error_larger() {
    let of = |name: &str, factor: f64| {
        let config = shipped(
            name,
            |states| {
                let coupling = &mut states["couplings"][1]["energy_hartree"][0]["coefficient"];
                *coupling = json!(8e-4 * factor);
            },
            &[("300.0, 200.0", "300.0")],
        );
        report(&golden_rule(&config, &[]))["results"][0].clone()
    };
    let [one, three] = [of("one", 1.0), of("three", 3.0)];
    let ratio = number(&three, "through_bridge_per_s") / number(&one, "through_bridge_per_s");
    assert!((ratio - 9.0).abs() < 1e-6, "{ratio}");
    let coupling = |row: &Value| number(&row["error_parts"], "coupling");
    assert!(coupling(&three) > 5.0 * coupling(&one));
}

#[test]
fn the_rows_have_a_table() {
    let config = shipped("table", |_| {}, &[("\"json\"", "\"csv\"")]);
    let output = golden_rule(&config, &[]);
    let text = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 3);
    assert!(lines[0].contains("ln_rate_low,ln_rate_high,through_bridge_per_s"));
    assert!(lines[1].contains(",ok,"));
}

#[test]
fn an_input_that_cannot_be_used_exits_two_and_says_why() {
    let keep = |_: &mut Value| {};
    let direct = |states: &mut Value| {
        states["couplings"][1]["between"] = json!(["bound", "repulsive"]);
    };
    let nowhere = |states: &mut Value| states["couplings"][0]["crossings_bohr"] = json!([]);
    let two = |states: &mut Value| states["states"].as_array_mut().unwrap().truncate(2);
    let cases: [(&str, &dyn Fn(&mut Value), &[(&str, &str)], &str); 7] = [
        ("direct", &direct, &[], "a coupling of their own"),
        ("nowhere", &nowhere, &[], "crossings_bohr"),
        ("two", &two, &[], "three states"),
        (
            "name",
            &keep,
            &[("bridge = \"ion pair\"", "bridge = \"ion\"")],
            "`ion`",
        ),
        (
            "energies",
            &keep,
            &[("temperatures = [300.0, 200.0]", "energies_kcal_mol = [5.0]")],
            "temperatures only",
        ),
        (
            "numbers",
            &keep,
            &[(
                "masses_amu",
                "reactant_bridge_coupling_cm1 = 10.0\nmasses_amu",
            )],
            "either model.states",
        ),
        ("masses", &keep, &[("[12.0]", "[12.0, 1.0]")], "masses_amu"),
    ];
    for (name, change, text, expected) in cases {
        let output = golden_rule(&shipped(name, change, text), &[]);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{name}: {errors}");
        assert!(errors.contains(expected), "{name}: {errors}");
        assert!(output.stdout.is_empty(), "{name}");
    }
}

/// `ln` of the exact rate through the bridge of the fixture over that of a direct coupling of
/// 10 cm^-1, without rotation.
const CURVES: [(f64, f64); 3] = [(200.0, -2.8469), (300.0, -2.8490), (500.0, -2.8485)];
/// The same with the bridge 1.3 kcal/mol below the crossing.
const LOW_BRIDGE: [f64; 3] = [-0.7356, -0.7396, -0.6376];
const MASSES: &str = "[15.99491462, 1.00782503]";
const LEVELS: &str = "reactant_bridge_coupling_cm1 = 100.0\nbridge_product_coupling_cm1 = 150.0";

fn curves(name: &str, kind: &str, couplings: &str, bridge: &str) -> Output {
    curves_at(2.2, name, kind, couplings, bridge)
}

/// This engine of the fixtures as a library in the folder.
fn build_engine(folder: &Path, library: &str, source: &str, define: Option<String>) {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(define)
        .args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(folder.join(library))
        .arg(fixtures.join(source))
        .arg("-lm")
        .status()
        .expect("run the C compiler");
    assert!(built.success());
}

/// The same with the crossing of the outer states at this bond length.
fn curves_at(crossing: f64, name: &str, kind: &str, couplings: &str, bridge: &str) -> Output {
    let folder = folder(name);
    let define = format!("-DCROSSING={crossing}");
    build_engine(&folder, "curves.so", "rgpot_two_curves.c", Some(define));
    for (file, bond) in [("minimum.xyz", 1.83), ("crossing.xyz", crossing)] {
        let [x, y, z] = [0.48, 0.6, 0.64].map(|part| part * bond * 0.529_177_210_903);
        std::fs::write(folder.join(file), format!("2\n\nO 0 0 0\nH {x} {y} {z}\n")).unwrap();
    }
    for state in ["reactant", "product", "bridge", "low-bridge", "deep-bridge"] {
        std::fs::write(folder.join(format!("{state}.txt")), state).unwrap();
    }
    let temperatures = CURVES.map(|(temperature, _)| temperature);
    let config = folder.join("config.toml");
    let text = format!(
        "schema_version = 1\ntemperatures = {temperatures:?}\n[system]\nname = \"curves\"\n\
         [model]\nkind = \"{kind}\"\nmasses_amu = {MASSES}\n{couplings}\n\
         [model.surfaces]\nkind = \"rgpot\"\n\
         minimum = \"minimum.xyz\"\ncrossing = \"crossing.xyz\"\n\
         reactant = {{ engine = \"curves.so\", config = \"reactant.txt\" }}\n\
         product = {{ engine = \"curves.so\", config = \"product.txt\" }}\n{bridge}\n"
    );
    std::fs::write(&config, text).unwrap();
    golden_rule(&config, &[])
}

/// The calls that the engines counted themselves, and those that the report has.
fn calls(output: &Output, report: &Value) -> [u64; 2] {
    let counted = String::from_utf8_lossy(&output.stderr)
        .lines()
        .filter_map(|line| line.strip_prefix("engine calls: ")?.parse::<u64>().ok())
        .sum();
    let rows = report["results"].as_array().unwrap();
    let told = (rows.iter().chain([&report["molecule"]]))
        .map(|part| part["engine_calls"].as_u64().unwrap())
        .sum();
    [counted, told]
}

#[test]
fn three_engines_give_the_exact_ratio_to_a_direct_coupling() {
    let bridge = "[model.bridge]\nengine = \"curves.so\"\nconfig = \"bridge.txt\"";
    let alone = curves("direct-engines", "molecule", "coupling_cm1 = 10.0", "");
    let output = curves("three-engines", "bridge", LEVELS, bridge);
    let (direct, through) = (report(&alone), report(&output));
    let [before, after] = [calls(&alone, &direct), calls(&output, &through)];
    // Both runs count the same calls beside their rows.
    assert_eq!(after[0] + before[1], after[1] + before[0]);
    let rows = through["results"].as_array().unwrap();
    for ((row, alone), (temperature, exact)) in
        (rows.iter().zip(direct["results"].as_array().unwrap())).zip(CURVES)
    {
        let ratio = number(row, "ln_rate") - number(&alone["level_mean"], "ln_instanton_rate");
        let surfaces = number(&row["error_parts"], "quadratic_surfaces");
        assert!(
            (ratio - exact).abs() < surfaces,
            "{temperature}: {ratio} {exact} {row:#}"
        );
        assert!(surfaces < 0.7, "{row:#}");
    }
}

#[test]
fn a_molecule_needs_its_bridge_in_the_form_of_the_other_surfaces() {
    for (name, couplings, bridge, expected) in [
        (
            "file",
            LEVELS,
            "[model.bridge]\nfile = \"b.json\"",
            "next to surfaces from rgpot",
        ),
        ("none", LEVELS, "", "model.bridge"),
        (
            "coupling",
            "reactant_bridge_coupling_cm1 = 100.0",
            "[model.bridge]\nengine = \"curves.so\"\nconfig = \"bridge.txt\"",
            "bridge_product_coupling_cm1",
        ),
    ] {
        let output = curves(&format!("molecule-{name}"), "bridge", couplings, bridge);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{name}: {errors}");
        assert!(errors.contains(expected), "{name}: {errors}");
    }
}

#[test]
fn a_bridge_below_the_crossing_has_the_reactant_along_the_path() {
    let bridge = "[model.bridge]\nengine = \"curves.so\"\nconfig = \"low-bridge.txt\"";
    let alone = curves("low-direct", "molecule", "coupling_cm1 = 10.0", "");
    let output = curves("low-bridge", "bridge", LEVELS, bridge);
    let (direct, through) = (report(&alone), report(&output));
    let direct = direct["results"].as_array().unwrap();
    for ((row, alone), exact) in
        (through["results"].as_array().unwrap().iter().zip(direct)).zip(LOW_BRIDGE)
    {
        assert!(number(row, "bridge_gap_kcal_mol") < 0.0);
        let ratio = number(row, "through_bridge_per_s").ln()
            - number(&alone["level_mean"], "ln_instanton_rate");
        let surfaces = number(&row["error_parts"], "quadratic_surfaces");
        assert!((ratio - exact).abs() < surfaces, "{ratio} {exact} {row:#}");
        // The quadratic surfaces of the crossing point are off by 0.40 to 0.73.
        assert!((ratio - exact).abs() < 0.2, "{ratio} {exact} {row:#}");
    }
    // Heat fills the bridge in the last row only.
    let says = |row: &Value| row["warning"].as_str().unwrap().contains("is populated");
    let rows = through["results"].as_array().unwrap();
    assert_eq!([0, 1, 2].map(|k| says(&rows[k])), [false, false, true]);
    let warning = rows[2]["warning"].as_str().unwrap();
    for field in ["through_bridge_per_s", "first_step_rate_per_s"] {
        assert!(warning.contains(field), "{warning}");
    }
}

/// The crossing is past the inflection of the Morse curve. The search for a path from there runs away
/// from the minimum, and the quadratic surfaces of the crossing point have a path that is far too
/// fast.
#[test]
fn a_first_step_next_to_a_crossing_where_the_reactant_bends_down_is_known() {
    let bridge = "[model.bridge]\nengine = \"curves.so\"\nconfig = \"deep-bridge.txt\"";
    // From the trace over both curves on a grid and over all rotations, by steepest descent over
    // the real time.
    for (crossing, exact) in [
        (2.7, [1028.2, 1099.0, 1299.0]),
        (2.9, [0.13724, 0.15037, 0.19493]),
    ] {
        let name = format!("bends-down-{crossing}");
        let through = report(&curves_at(crossing, &name, "bridge", LEVELS, bridge));
        for (row, exact) in through["results"].as_array().unwrap().iter().zip(exact) {
            let first = number(row, "first_step_rate_per_s");
            assert!((first / exact).ln().abs() < 0.1, "{first} {exact} {row:#}");
            let warning = row["warning"].as_str().unwrap();
            assert!(!warning.contains("first step to the bridge"), "{warning}");
        }
    }
}

/// The path of the inverted first step and that of the second one leave the surfaces of the crossing
/// point, and the reactant bends down there.
#[test]
fn both_steps_of_a_molecule_have_a_path_on_the_surfaces_of_their_engines() {
    let bridge = "[model.bridge]\nengine = \"curves.so\"\nconfig = \"low-bridge.txt\"";
    let through = report(&curves_at(2.5, "both-steps", "bridge", LEVELS, bridge));
    // As above, with the trace of the first step continued past the end of the times.
    let exact = [
        (2.4718e-21, 1.9792e-21),
        (2.4057e-10, 1.9221e-10),
        (0.148_51, 0.118_40),
    ];
    for (row, exact) in through["results"].as_array().unwrap().iter().zip(exact) {
        let first = number(row, "first_step_rate_per_s") / exact.0;
        let both = number(row, "two_step_rate_per_s") / exact.1;
        assert!(first.ln().abs() < 0.3, "{first} {row:#}");
        assert!(both.ln().abs() < 0.3, "{both} {row:#}");
        let warning = row["warning"].as_str().unwrap_or_default();
        for text in [
            "upper limit",
            "step to the bridge is",
            "step from the bridge is",
        ] {
            assert!(!warning.contains(text), "{warning}");
        }
    }
}

/// A carbon between a hydrogen and an oxygen with these masses, on engines of springs. The
/// minimum and the crossing have the places of the hydrogen and of the oxygen in Angstrom.
fn three_atoms(
    name: &str,
    [temperature, first_coupling, second_coupling]: [f64; 3],
    masses: [f64; 3],
    states: [(&str, &str); 3],
    places: [(&str, &str, f64); 2],
) -> Value {
    let folder = folder(name);
    build_engine(&folder, "springs.so", "rgpot_springs.c", None);
    for (state, terms) in states {
        std::fs::write(folder.join(format!("{state}.txt")), terms).unwrap();
    }
    for (file, hydrogen, oxygen) in places {
        let text = format!("3\n\nH {hydrogen}\nC 0 0 0\nO 0 0 {oxygen}\n");
        std::fs::write(folder.join(format!("{file}.xyz")), text).unwrap();
    }
    let config = folder.join("config.toml");
    let text = format!(
        "schema_version = 1\ntemperatures = [{temperature:?}]\n[system]\nname = \"three\"\n\
         [model]\nkind = \"bridge\"\nmasses_amu = {masses:?}\n\
         reactant_bridge_coupling_cm1 = {first_coupling}\n\
         bridge_product_coupling_cm1 = {second_coupling}\n\
         [model.surfaces]\nkind = \"rgpot\"\n\
         minimum = \"minimum.xyz\"\ncrossing = \"crossing.xyz\"\n\
         reactant = {{ engine = \"springs.so\", config = \"reactant.txt\" }}\n\
         product = {{ engine = \"springs.so\", config = \"product.txt\" }}\n\
         [model.bridge]\nengine = \"springs.so\"\nconfig = \"bridge.txt\"\n"
    );
    std::fs::write(&config, text).unwrap();
    report(&golden_rule(&config, &[]))["results"][0].clone()
}

/// The reactant is bent and the crossing point is straight. The second derivatives leave the bend
/// of the crossing of the reactant and the bridge open, and that of the bridge is stiff.
#[test]
fn the_levels_of_a_straight_bridge_have_its_own_bend_in_their_upper_limit() {
    let states = [
        (
            "reactant",
            "morse 0 1 0.08759935311904214 1.3249355269083352 2.1\n\
             morse 1 2 0.1491367016426918 1.2659317923532296 2.3\n\
             cosine 0 1 2 0 0.20605384370343915 -0.6944939267844126\n",
        ),
        (
            "bridge",
            "energy 0.021559179986464158\n\
             morse 0 1 0.09435676485982018 1.297344658862931 2.315729226309043\n\
             morse 1 2 0.12697596066388683 1.2979503818425349 2.375016437045827\n\
             cosine 0 1 2 0.035100094392710265 0.055155139401113384 -1\n",
        ),
        (
            "product",
            "energy 0.012883817299308223\n\
             morse 0 1 0.2245016962459776 1.0876474914625807 2.291635793515813\n\
             morse 1 2 0.17880415160769916 0.9555299711542441 2.381566529672065\n\
             cosine 0 1 2 0.05982840077100468 0.036757069870018 -1\n",
        ),
    ];
    let places = [
        (
            "minimum",
            "0.7995587126191 0 -0.77177175424618",
            1.2171075850769,
        ),
        ("crossing", "0 0 -1.19559478217113", 1.24337329831238),
    ];
    let row = three_atoms(
        "limit-from-levels",
        [2000.0, 7.717728404734452, 21.577686281983585],
        [4000.0, 3000.0, 6400.0],
        states,
        places,
    );
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("is an upper limit of it"), "{warning}");
    // The classical rate over the two surfaces, which is exact for masses this large.
    let over = number(&row, "first_step_rate_per_s") / 8.37e7;
    assert!((1.0..100.0).contains(&over), "{over} {row:#}");
}

/// The straight reactant and the bridge meet only in a bent molecule. The path between them stays
/// straight, and its hop goes out a little more with each Hessian: the changes of `ln k` fall below
/// the bar while as much is still to come. The rate was 20 times above the classical one.
#[test]
fn a_first_step_whose_path_drifts_on_has_no_rate() {
    let states = [
        (
            "reactant",
            "morse 0 1 0.1914722588382301 1.1936561363037443 2.1\n\
             morse 1 2 0.15425933749085433 1.1391871075265985 2.3\n\
             cosine 0 1 2 0.07821220104878268 0.02522784152959137 -1\n",
        ),
        (
            "bridge",
            "energy 0.09516044157187695\n\
             pull 0 1 -0.031869477709052074 2.8702645361361485\n\
             spring 0 1 0.52918688553925 2.8702645361361485\n\
             pull 1 2 -0.008821358546678818 2.381660285596168\n\
             spring 1 2 0.4411595984149391 2.381660285596168\n\
             cosine 0 1 2 0.04047899018068203 0.049552052861680594 -1\n",
        ),
        (
            "product",
            "energy 0.07043571098669545\n\
             pull 0 1 -0.06253642149779073 2.8702645361361485\n\
             spring 0 1 0.4811808307158493 2.8702645361361485\n\
             pull 1 2 -0.016233100748960835 2.381660285596168\n\
             spring 1 2 0.347517936122415 2.381660285596168\n\
             cosine 0 1 2 0.07806087138826878 0.07025284437427082 -1\n",
        ),
    ];
    let row = three_atoms(
        "drifting-path",
        [500.0, 12.594438217212298, 34.63406984952587],
        [400.0, 4800.0, 6400.0],
        states,
        [
            ("minimum", "0 0 -1.1112721428963", 1.2171075850769),
            ("crossing", "0 0 -1.51887858178632", 1.26032034725022),
        ],
    );
    assert!(row["first_step_rate_per_s"].is_null(), "{row:#}");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("its rate still changes with each Hessian"),
        "{warning}"
    );
}

/// The bridge and the product slope the same way where they cross, and the quadratic surfaces there
/// do not hold along the path of the second step.
#[test]
fn an_inverted_second_step_next_to_a_morse_curve_has_the_surfaces_of_its_engines() {
    let folder = folder("inverted-on-engines");
    build_engine(&folder, "curves.so", "rgpot_two_curves.c", None);
    for (state, curve) in [
        (
            "reactant",
            "own-morse 0 0.16134381784679333 1.1151638100880923 1.83",
        ),
        (
            "product",
            "own-parabola 0.009596433245503301 2.080687022928701 -0.06594669699314301 \
             0.4807629747122259",
        ),
        (
            "bridge",
            "own-morse 0.0010205863797544822 0.14580451369198655 1.060548986336105 \
             2.18769140940364",
        ),
    ] {
        std::fs::write(folder.join(format!("{state}.txt")), curve).unwrap();
    }
    for (file, bond) in [("minimum", 1.83), ("crossing", 2.080_687_022_928_701)] {
        let [x, y, z] = [0.48, 0.6, 0.64].map(|part| part * bond * 0.529_177_210_903);
        let text = format!("2\n\nO 0 0 0\nH {x} {y} {z}\n");
        std::fs::write(folder.join(format!("{file}.xyz")), text).unwrap();
    }
    let config = folder.join("config.toml");
    let text = format!(
        "schema_version = 1\ntemperatures = [800.0]\n[system]\nname = \"inverted\"\n\
         [model]\nkind = \"bridge\"\nmasses_amu = {MASSES}\n\
         reactant_bridge_coupling_cm1 = 54.05940364708068\n\
         bridge_product_coupling_cm1 = 5.193910517957953\n\
         [model.surfaces]\nkind = \"rgpot\"\n\
         minimum = \"minimum.xyz\"\ncrossing = \"crossing.xyz\"\n\
         reactant = {{ engine = \"curves.so\", config = \"reactant.txt\" }}\n\
         product = {{ engine = \"curves.so\", config = \"product.txt\" }}\n\
         [model.bridge]\nengine = \"curves.so\"\nconfig = \"bridge.txt\"\n"
    );
    std::fs::write(&config, text).unwrap();
    let row = report(&golden_rule(&config, &[]))["results"][0].clone();
    // From the traces over the curves on a grid and over all rotations, by steepest descent over
    // the real time, that of the second step continued to a negative time.
    let both = number(&row, "two_step_rate_per_s") / 3.2485e8;
    assert!(both.ln().abs() < 0.3, "{both} {row:#}");
}

/// The path moves away from the crossing point until `ln k` changes by 0.07 only, and is too far
/// there. The next ones come back to just inside the limit, where the rate was 11 000 times below
/// the classical one.
#[test]
fn a_first_step_that_is_too_far_stays_out_where_a_later_path_is_near_enough() {
    let states = [
        (
            "reactant",
            "morse 0 1 0.2777415880581941 0.946729474869839 2.1\n\
             morse 1 2 0.1326341157333649 1.315369870595917 2.3\n\
             cosine 0 1 2 0 0.23527075169466063 -0.8793407367198004\n",
        ),
        (
            "bridge",
            "energy 0.03542829605914383\n\
             morse 0 1 0.08360884542195915 1.3892856481108253 2.387054177787823\n\
             morse 1 2 0.2575300221192792 0.9669451654272827 2.4315882106696005\n\
             cosine 0 1 2 0.010296349238261606 0.039196835710970523 -0.95\n",
        ),
        (
            "product",
            "energy 0.004265440819490983\n\
             morse 0 1 0.23089446092843893 0.9475008313222453 2.3701323181937703\n\
             morse 1 2 0.15464287182451775 1.1140186517474682 2.454259221564451\n\
             cosine 0 1 2 0.013537292661211635 0.099064820692145 -0.95\n",
        ),
    ];
    let row = three_atoms(
        "path-too-far",
        [500.0, 25.148928620640625, 26.932293182865823],
        [1500.0, 4800.0, 3000.0],
        states,
        [
            (
                "minimum",
                "0.52918012696985 0 -0.97718686483062",
                1.2171075850769,
            ),
            (
                "crossing",
                "0.3737762121982 0 -1.13718980111556",
                1.26421786446278,
            ),
        ],
    );
    assert!(row["first_step_rate_per_s"].is_null(), "{row:#}");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("the first step to the bridge is not known: its path changes the state"),
        "{warning}"
    );
}

/// A molecule of two atoms of this length with quadratic surfaces along its bond, at its minimum
/// and at the crossing of the outer states. The bridge has this energy there, and the product this
/// slope.
fn two_atoms(name: &str, length: f64, bridge: f64, product: f64) -> Value {
    let folder = folder(name);
    let point = |bond: f64, energy: f64, slope: f64, curvature: f64| {
        let mut hessian = vec![0.0; 36];
        for (axis, value) in [(0, curvature), (1, slope / bond), (2, slope / bond)] {
            for (row, column, sign) in [(0, 0, 1.0), (3, 3, 1.0), (0, 3, -1.0), (3, 0, -1.0)] {
                hessian[(row + axis) * 6 + column + axis] = sign * value;
            }
        }
        json!({
            "elements": ["C", "C"],
            "coordinates_bohr": [0.0, 0.0, 0.0, bond, 0.0, 0.0],
            "energy_hartree": energy,
            "gradient_hartree_bohr": [-slope, 0.0, 0.0, slope, 0.0, 0.0],
            "hessian_hartree_bohr2": hessian,
        })
    };
    let top = length + 0.5;
    for (file, value) in [
        ("minimum", point(length, 0.0, 0.0, 0.22)),
        ("reactant", point(top, 0.0275, 0.11, 0.22)),
        ("bridge", point(top, bridge, 0.03, 0.26)),
        ("product", point(top, 0.0275, product, 0.0)),
    ] {
        std::fs::write(folder.join(format!("{file}.json")), value.to_string()).unwrap();
    }
    let config = folder.join("config.toml");
    let text = "schema_version = 1\ntemperatures = [300.0]\n[system]\nname = \"files\"\n\
         [model]\nkind = \"bridge\"\nmasses_amu = [24.0, 24.0]\n\
         reactant_bridge_coupling_cm1 = 100.0\nbridge_product_coupling_cm1 = 150.0\n\
         [model.surfaces]\nkind = \"quadratic\"\nminimum = \"minimum.json\"\n\
         reactant = \"reactant.json\"\nproduct = \"product.json\"\n\
         [model.bridge]\nfile = \"bridge.json\"\n";
    std::fs::write(&config, text).unwrap();
    report(&golden_rule(&config, &[]))["results"][0].clone()
}

#[test]
fn two_atoms_from_files_have_the_rate_of_their_surfaces_and_no_error() {
    let row = two_atoms("files", 400.0, 0.0525, -0.06);
    assert_eq!(row["status"], "approximate", "{row:#}");
    assert!((number(&row, "ln_rate") - 1.210_815e-2_f64.ln()).abs() < 0.2);
    assert!(row["ln_rate_error"].is_null(), "{row:#}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("Engines for both states"), "{warning}");
}

#[test]
fn an_inverted_second_step_of_a_molecule_has_a_rate_only_with_a_path() {
    // The product falls the same way as the bridge at their crossing. The exact rate of the second
    // step is from the trace over both curves on a grid, continued to a negative time.
    let row = two_atoms("inverted", 400.0, 0.0275, 0.06);
    let two = number(&row, "two_step_rate_per_s");
    assert!((two / 6.666 - 1.0).abs() < 0.01, "{row:#}");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("two_step_rate_per_s is an upper limit too"),
        "{warning}"
    );

    // With the bridge higher up these two never meet.
    let row = two_atoms("apart", 400.0, 0.035, 0.06);
    assert!(row["two_step_rate_per_s"].is_null(), "{row:#}");
    assert!(number(&row, "first_step_rate_per_s") > 0.0);
    let warning = row["warning"].as_str().unwrap();
    for text in [
        "second step from the bridge is not known",
        "rate_per_s has the first step",
    ] {
        assert!(warning.contains(text), "{warning}");
    }
}
