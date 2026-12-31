//! The `golden-rule` command for a linear molecule with atoms next to its line.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Value};

/// Stretches and the bend of O-C-S in hartree per square bohr, and per square radian.
const STRETCHES: [f64; 2] = [1.0, 0.45];
const BEND: f64 = 0.11;
/// Bonds in bohr.
const BONDS: [f64; 2] = [2.19, 2.95];
/// The product pushes the second bond apart with this slope from this energy.
const SLOPE: f64 = 0.12;
const HEIGHT: f64 = 0.11;

/// The product along the second bond: its energy and slope at the bond of the reactant, and its
/// force constant.
#[derive(Clone, Copy)]
struct Product {
    height: f64,
    slope: f64,
    constant: f64,
}

const STRAIGHT: Product = Product {
    height: HEIGHT,
    slope: SLOPE,
    constant: 0.0,
};

/// One state in a harmonic surface, with the second bond longer by `stretch`.
fn state(
    stretch: f64,
    product: Option<Product>,
    place: &dyn Fn(usize, [f64; 3]) -> [f64; 3],
) -> Value {
    state_with(stretch, product, BEND, place)
}

fn state_with(
    stretch: f64,
    product: Option<Product>,
    bend: f64,
    place: &dyn Fn(usize, [f64; 3]) -> [f64; 3],
) -> Value {
    let [first, second] = [BONDS[0], BONDS[1] + stretch];
    let [k1, k2] = [
        STRETCHES[0],
        product.map_or(STRETCHES[1], |product| product.constant),
    ];
    let slope = k2 * stretch - product.map_or(0.0, |product| product.slope);
    let along = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]];
    let across = [1.0 / first, -1.0 / first - 1.0 / second, 1.0 / second];
    let mut hessian = vec![0.0; 81];
    for i in 0..3 {
        for j in 0..3 {
            let mut set =
                |axis: usize, value: f64| hessian[9 * (3 * i + axis) + 3 * j + axis] = value;
            set(
                2,
                k1 * along[0][i] * along[0][j] + k2 * along[1][i] * along[1][j],
            );
            // A stretched bond also holds its atoms on the line.
            let pull = slope / second * along[1][i] * along[1][j];
            set(0, bend * across[i] * across[j] + pull);
            set(1, bend * across[i] * across[j] + pull);
        }
    }
    let mut gradient = [0.0; 9];
    gradient[5] = -slope;
    gradient[8] = slope;
    let energy = product.map_or(0.0, |product| product.height - product.slope * stretch)
        + 0.5 * k2 * stretch * stretch;
    let coordinates: Vec<f64> = [0.0, first, first + second]
        .iter()
        .enumerate()
        .flat_map(|(atom, z)| place(atom, [0.0, 0.0, *z]))
        .collect();
    json!({
        "elements": ["O", "C", "S"],
        "coordinates_bohr": coordinates,
        "energy_hartree": energy,
        "gradient_hartree_bohr": gradient,
        "hessian_hartree_bohr2": hessian,
    })
}

fn run(name: &str, rows: &str, place: &dyn Fn(usize, [f64; 3]) -> [f64; 3]) -> Value {
    run_with(name, rows, STRAIGHT, place)
}

fn run_with(
    name: &str,
    rows: &str,
    product: Product,
    place: &dyn Fn(usize, [f64; 3]) -> [f64; 3],
) -> Value {
    report(&output_of(name, rows, product, [BEND; 2], place))
}

/// `bends` are those of the reactant and the product.
fn output_of(
    name: &str,
    rows: &str,
    product: Product,
    bends: [f64; 2],
    place: &dyn Fn(usize, [f64; 3]) -> [f64; 3],
) -> Output {
    let folder: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("linear-{name}"));
    std::fs::create_dir_all(&folder).unwrap();
    let Product {
        height,
        slope,
        constant,
    } = product;
    let bend = STRETCHES[1] - constant;
    let crossing = (-slope + (slope * slope + 2.0 * bend * height).sqrt()) / bend;
    for (file, stretch, product) in [
        ("minimum", 0.0, None),
        ("reactant", crossing, None),
        ("product", crossing, Some(product)),
    ] {
        let bend = bends[usize::from(product.is_some())];
        let text = state_with(stretch, product, bend, place).to_string();
        std::fs::write(folder.join(format!("{file}.json")), text).unwrap();
    }
    let config = folder.join("linear.toml");
    let text = format!(
        "schema_version = 1\n{rows}\n[system]\nname = \"OCS\"\n[model]\nkind = \"molecule\"\n\
         masses_amu = [15.9949, 12.0, 31.97207]\ncoupling_cm1 = 50.0\n[model.surfaces]\n\
         kind = \"quadratic\"\nminimum = \"minimum.json\"\nreactant = \"reactant.json\"\n\
         product = \"product.json\"\n"
    );
    std::fs::write(&config, text).unwrap();
    command(&config)
}

fn command(config: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(config)
        .output()
        .unwrap()
}

fn report(output: &Output) -> Value {
    let errors = String::from_utf8_lossy(&output.stderr);
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {errors}"))
}

fn first(report: &Value) -> &Value {
    &report["results"][0]
}

/// What every row from files says about a linear structure.
const NOT_KNOWN: &str = "the fourth order of the bends of a linear structure is not known, so the \
                         error of the rate can miss its part";
const THERMAL: &str = "temperatures = [1000.0]";

#[test]
fn an_atom_next_to_the_line_changes_no_rate() {
    for rows in [
        THERMAL,
        "energies_kcal_mol = [40.0]\nangular_momenta = [20]",
    ] {
        let rotation = |report: &Value| report["modes"].as_u64();
        let straight = run("straight", rows, &|_, x| x);
        assert_eq!(rotation(&straight), Some(4));
        let rate = first(&straight)["rate_per_s"].as_f64().unwrap();
        for moved in 0..3 {
            for far in [0.0, 100.0] {
                let place = |atom: usize, [x, y, z]: [f64; 3]| {
                    let off = if atom == moved { 1e-6 } else { 0.0 };
                    [x + far + off, y + far, z]
                };
                let found = run("near", rows, &place);
                assert_eq!(rotation(&found), Some(4), "{moved} {far}");
                let row = first(&found);
                assert_eq!(row["status"], first(&straight)["status"], "{row}");
                assert_eq!(row["warning"].as_str(), Some(NOT_KNOWN), "{row}");
                let near = row["rate_per_s"].as_f64().unwrap();
                assert!((near / rate - 1.0).abs() < 1e-5, "{near} {rate}");
            }
        }
    }
}

/// `found` has the rates of `straight` within its errors, and says which structures were moved.
fn has_the_rates_of_the_line(found: &Value, straight: &Value, moved: [Option<f64>; 2]) {
    assert_eq!(found["modes"], 4);
    let rows = |report: &Value| report["results"].as_array().unwrap().clone();
    let rate = |row: &Value| {
        row["rate_per_s"]
            .as_f64()
            .unwrap_or_else(|| panic!("{row}"))
    };
    for (row, expected) in rows(found).iter().zip(&rows(straight)) {
        let off = (rate(row) / rate(expected)).ln().abs();
        let error = row["ln_rate_error"].as_f64().unwrap();
        assert!(off < error && off < 1e-3, "{off} {error}");
        assert_eq!(row["status"], expected["status"], "{row}");
        // The product is flat along its bond, and 1e-3 bohr off the line give it 0.01 per cm there,
        // which is too slow to follow until it comes back.
        let said = row["warning"].as_str();
        let said = said.map(|text| {
            text.split_once("; the integral over the time on the harmonic")
                .map_or(text, |(rest, _)| rest)
        });
        assert_eq!(said, expected["warning"].as_str());
        assert!(expected["channels"][0]["moved_onto_line"].is_null());
        for (name, distance) in ["reactant", "crossing"].into_iter().zip(moved) {
            let place = &row["channels"][0]["moved_onto_line"][name];
            let said = place["distance_bohr"].as_f64();
            match (said, distance) {
                (Some(said), Some(distance)) => {
                    assert!(said > 0.3 * distance && said < distance, "{said}");
                    assert!(place["ln_error"].as_f64().unwrap() <= error, "{place}");
                }
                (said, distance) => assert_eq!(said, distance),
            }
        }
    }
}

const DOWN_TO_THE_COLD: &str = "temperatures = [1000.0, 300.0, 150.0]";

/// The bends of the two states differ, so a bend that is counted as a turn shows in the cold.
#[test]
fn an_almost_linear_molecule_is_put_onto_its_line() {
    let straight = run("cold", DOWN_TO_THE_COLD, &|_, x| x);
    let place = |atom: usize, [x, y, z]: [f64; 3]| [x + if atom == 1 { 1e-4 } else { 0.0 }, y, z];
    let found = run("almost", DOWN_TO_THE_COLD, &place);
    has_the_rates_of_the_line(&found, &straight, [Some(1e-4); 2]);
}

/// The minimum has more decimals than the crossing point.
#[test]
fn a_crossing_point_off_the_line_of_a_linear_minimum_is_put_onto_it() {
    let straight = run("cold-too", DOWN_TO_THE_COLD, &|_, x| x);
    let place = |atom: usize, [x, y, z]: [f64; 3]| {
        [x + if atom == 1 && z > 0.0 { 1e-3 } else { 0.0 }, y, z]
    };
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("linear-mixed");
    run("mixed", DOWN_TO_THE_COLD, &place);
    let minimum = state(0.0, None, &|_, x| x).to_string();
    std::fs::write(folder.join("minimum.json"), minimum).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(folder.join("linear.toml"))
        .output()
        .unwrap();
    let found: Value = serde_json::from_slice(&output.stdout).unwrap();
    has_the_rates_of_the_line(&found, &straight, [None, Some(1e-3)]);
}

/// The minimum of the product is above that of the reactant, and its lowest level is 1.1 kcal/mol
/// below. The numbers are from steepest descent at the smallest correlation function of these
/// surfaces, computed without the code of this crate.
#[test]
fn the_cold_rate_comes_from_the_state_with_the_higher_lowest_level() {
    let product = Product {
        height: 0.010_720_998_462_330_102,
        slope: 2e-3,
        constant: 2e-4,
    };
    let rows = |name: &str, rows: &str| {
        let report = run_with(name, rows, product, &|_, x| x);
        report["results"].as_array().unwrap().clone()
    };
    let expected = [-131.396, -126.484, -122.974, -107.581];
    for (row, expected) in rows("higher", "temperatures = [5.0, 7.0, 10.0, 14.0]")
        .iter()
        .zip(expected)
    {
        let found = row["ln_rate"].as_f64().unwrap_or_else(|| panic!("{row}"));
        assert!((found - expected).abs() < 0.3, "{found} {expected}");
    }
    let row = &rows("higher-energy", "energies_kcal_mol = [60.0]")[0];
    let level = row["lowest_levels"][0]["energy_kcal_mol"].as_f64().unwrap();
    assert!((level - 0.1710).abs() < 1e-3, "{level}");
}

/// Boltzmann's constant in hartree per kelvin.
const KB: f64 = 3.166_811_563e-6;

/// `rows` of a molecule whose reactant and product have bends of these force constants, in units
/// of `k_B T` at 1000 K.
fn soft(name: &str, rows: &str, bends: [f64; 2]) -> Output {
    let bends = bends.map(|bend| bend * KB * 1000.0);
    output_of(name, rows, STRAIGHT, bends, &|_, x| x)
}

const STIFF: f64 = 30.0;

/// The curvature is zero, so no temperature has a rate.
#[test]
fn a_reactant_with_a_flat_bend_is_refused_by_name() {
    for bend in [0.0, 1e-6, -1e-6] {
        let output = soft("flat", THERMAL, [bend, STIFF]);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{bend}: {errors}");
        for part in ["minimum of the reactant is straight", "bend O-C-S is flat"] {
            assert!(errors.contains(part), "{bend}: {errors}");
        }
    }
}

/// The harmonic bend is as wide as the sphere at half of `k_B T`. Just inside of it there is a
/// rate whose error is not known, and the same bend is narrow enough in the cold.
#[test]
fn a_bend_wider_than_the_sphere_has_no_rate() {
    let rows = |name: &str, bend: f64| {
        let temperatures = "temperatures = [1000.0, 300.0, 100.0]";
        let found = report(&soft(name, temperatures, [bend, STIFF]));
        found["results"].as_array().unwrap().clone()
    };
    let wide = rows("wider", 0.49);
    assert_eq!(wide[0]["status"], "refused", "{}", wide[0]);
    assert!(wide[0]["rate_per_s"].is_null() && wide[0]["classical_rate_per_s"].is_null());
    let reason = wide[0]["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("bend O-C-S is flat") && reason.contains("sphere"),
        "{reason}"
    );
    for rows in [wide, rows("inside", 0.51)] {
        for row in &rows[..2] {
            if row["status"] == "refused" {
                continue;
            }
            assert_eq!(row["status"], "approximate", "{row}");
            assert!(
                row["rate_per_s"].is_number() && row["ln_rate_error"].is_null(),
                "{row}"
            );
            let warning = row["warning"].as_str().unwrap();
            assert!(warning.contains("harmonic bend O-C-S is"), "{warning}");
        }
        assert_ne!(rows[1]["status"], "refused");
        assert_eq!(rows[2]["status"], "ok", "{}", rows[2]);
        assert!(rows[2]["ln_rate_error"].is_number());
    }
}

/// The density of states at an energy has the same harmonic bend.
#[test]
fn a_flat_bend_has_no_rate_at_an_energy() {
    let status = |name: &str, bend: f64| {
        let found = report(&soft(name, "energies_kcal_mol = [40.0]", [bend, STIFF]));
        first(&found)["status"].as_str().unwrap().to_string()
    };
    assert_eq!(status("flat-energy", 0.01), "refused");
    assert_eq!(status("stiff-energy", STIFF), "ok");
}

/// The product falls along its bend, which leaves the crossing flat while the reactant is held.
#[test]
fn a_flat_bend_in_the_crossing_has_no_rate() {
    let row = |name: &str, bends: [f64; 2]| first(&report(&soft(name, THERMAL, bends))).clone();
    let flat = row("flat-crossing", [3.0, -1.5]);
    assert_eq!(flat["status"], "refused", "{flat}");
    let reason = flat["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("crossing point is straight and its bend O-C-S is flat"),
        "{reason}"
    );
    assert_eq!(row("held-crossing", [STIFF; 2])["status"], "ok");
}

/// Just next to the line, bends that differ by 2 % have a very large fourth order or noise.
#[test]
fn a_difference_of_the_bends_in_a_file_is_noise_and_the_row_says_so() {
    let place = |atom: usize, [x, y, z]: [f64; 3]| [x + if atom == 1 { 1e-3 } else { 0.0 }, y, z];
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("linear-unequal");
    run("unequal", THERMAL, &place);
    for file in ["reactant.json", "product.json"] {
        let path = folder.join(file);
        let mut point: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let value = &mut point["hessian_hartree_bohr2"][9 * (3 * i + 1) + 3 * j + 1];
                *value = json!(0.98 * value.as_f64().unwrap());
            }
        }
        std::fs::write(path, point.to_string()).unwrap();
    }
    let row = first(&report(&command(&folder.join("linear.toml")))).clone();
    assert_eq!(row["status"], "approximate", "{row}");
    assert!(row["rate_per_s"].as_f64().unwrap() > 0.0);
    assert!(row["warning"].as_str().unwrap().contains("taken for noise"));
}

/// A folder for a test, with the engine of atoms on springs in it.
fn springs(name: &str) -> (PathBuf, PathBuf) {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&folder).unwrap();
    let library = folder.join("springs.so");
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_springs.c");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-O2", "-o"])
        .args([&library, &source])
        .arg("-lm")
        .status()
        .unwrap();
    assert!(built.success());
    (folder, library)
}

/// The bonds of the crossing point and the terms of the two states below.
const SPRINGS_CROSSING: [f64; 2] = [2.251_020_403_429_506_7, 4.475_510_188_828_411];
const SPRINGS_STATES: [&str; 2] = [
    "spring 0 1 0.5 2.08\nspring 1 2 0.45 2.2777777777777777\npull 0 2 -0.01 0.0\n",
    "energy -0.01\nspring 0 1 0.5 2.48\nspring 1 2 0.45 2.077777777777778\npull 0 2 -0.01 0.0\n",
];

/// Three heavy atoms on springs. The product has one between its outer atoms that is as long as
/// they are apart at the crossing, so it changes the fourth order of the bend and no force there.
/// The classical integral over the bonds and the angle has the rate `exp(change)` times the
/// harmonic one.
#[test]
fn engines_have_the_bends_in_the_rate_or_their_fourth_order_in_the_error() {
    let (folder, library) = springs("linear-engines");
    let write = |name: &str, text: String| std::fs::write(folder.join(name), text).unwrap();
    let states = SPRINGS_STATES;
    write("reactant.txt", states[0].into());
    let angstrom = |bohr: f64| 0.529_177_210_903 * bohr;
    let shape = |first: f64, both: f64| {
        let [first, both] = [first, both].map(angstrom);
        format!("3\n\nO 0 0 0\nC 0 0 {first:.12}\nS 0 0 {both:.12}\n")
    };
    write("minimum.xyz", shape(2.1, 4.4));
    write(
        "crossing.xyz",
        shape(SPRINGS_CROSSING[0], SPRINGS_CROSSING[1]),
    );
    for (name, rates) in [
        ("thermal.toml", "temperatures = [500.0, 300.0]"),
        ("energy.toml", "energies_kcal_mol = [6.0]"),
    ] {
        write(
            name,
            format!(
                "schema_version = 1\n{rates}\n[system]\nname = \"springs\"\n\
                 [model]\nkind = \"molecule\"\nmasses_amu = [1599.49, 1200.0, 3197.207]\n\
                 coupling_cm1 = 10.0\n[model.surfaces]\nkind = \"rgpot\"\n\
                 minimum = \"minimum.xyz\"\ncrossing = \"crossing.xyz\"\n\
                 reactant = {{ engine = {library:?}, config = \"reactant.txt\" }}\n\
                 product = {{ engine = {library:?}, config = \"product.txt\" }}\n"
            ),
        );
    }
    for (between, changes) in [(0.1, [-0.277, -0.198]), (0.0, [0.0; 2])] {
        let spring = format!("spring 0 2 {between} {}\n", SPRINGS_CROSSING[1]);
        write("product.txt", format!("{}{spring}", states[1]));
        let thermal = report(&command(&folder.join("thermal.toml")));
        for (row, change) in thermal["results"].as_array().unwrap().iter().zip(changes) {
            assert_eq!(row["status"], "ok", "{row}");
            assert!(row["warning"].is_null(), "{row}");
            let bends = &row["channels"][0]["near_line"];
            assert_eq!(bends["over_all_angles"], true, "{row}");
            let [reactant, crossing] =
                ["reactant", "crossing"].map(|place| bends[place]["ln_factor"].as_f64().unwrap());
            let off = (crossing - reactant - change).abs();
            assert!(off < 0.005, "{change}: {bends}");
            assert!(row["ln_rate_error"].as_f64().unwrap() > off, "{row}");
        }
        // A rate at an energy has no integral over the angle. The molecule at 6 kcal/mol is
        // about as warm as at 300 K.
        let at_energy = first(&report(&command(&folder.join("energy.toml")))).clone();
        let change = changes[1];
        let found = &at_energy["channels"][0]["fourth_order_of_bends"];
        let sum: f64 = ["reactant", "crossing"]
            .map(|place| found[place].as_f64().unwrap())
            .iter()
            .sum();
        assert!((sum - change).abs() < 0.04, "{change}: {found}");
        let error = at_energy["ln_error"].as_f64().unwrap();
        assert!(error >= sum.abs(), "{at_energy}");
        let says = at_energy["warning"].as_str().unwrap_or_default();
        assert_eq!(
            says.contains("energies along the bends"),
            change != 0.0,
            "{says}"
        );
    }
}

/// The rates of four atoms on springs at 500 and 300 K. `states` are the terms of the reactant and
/// the product, and `places` those of the last three atoms at the minimum and the crossing point in
/// angstrom.
fn four_atoms(
    name: &str,
    elements: [&str; 4],
    masses: [f64; 4],
    states: [&str; 2],
    places: [[f64; 3]; 2],
) -> Value {
    let (folder, library) = springs(name);
    let write = |name: &str, text: &str| std::fs::write(folder.join(name), text).unwrap();
    write("reactant.txt", states[0]);
    write("product.txt", states[1]);
    let [a, b, c, d] = elements;
    for (name, [one, two, three]) in ["minimum.xyz", "crossing.xyz"].into_iter().zip(places) {
        let atoms = format!("{a} 0 0 0\n{b} 0 0 {one:.14}\n{c} 0 0 {two:.14}\n{d} 0 0 {three:.14}");
        write(name, &format!("4\n\n{atoms}\n"));
    }
    write(
        "engines.toml",
        &format!(
            "schema_version = 1\ntemperatures = [500.0, 300.0]\n[system]\nname = \"springs\"\n\
             [model]\nkind = \"molecule\"\nmasses_amu = {masses:?}\n\
             coupling_cm1 = 10.0\n[model.surfaces]\nkind = \"rgpot\"\nminimum = \"minimum.xyz\"\n\
             crossing = \"crossing.xyz\"\n\
             reactant = {{ engine = {library:?}, config = \"reactant.txt\" }}\n\
             product = {{ engine = {library:?}, config = \"product.txt\" }}\n"
        ),
    );
    let report = report(&command(&folder.join("engines.toml")));
    assert_eq!(report["results"].as_array().unwrap().len(), 2);
    report
}

/// Four atoms on springs have two pairs of bends, and a fourth order couples them. Without it the
/// changes would be -0.20 and -0.14. The classical integral over the bonds, both bends and the
/// angle between their planes has the ones here.
#[test]
fn the_rate_of_four_atoms_has_the_coupling_of_their_two_pairs_of_bends() {
    let report = four_atoms(
        "linear-four-atoms",
        ["O", "C", "C", "S"],
        // Masses for which the rate has almost no tunnelling. The change does not depend on them.
        [267_908.0, 42_340.0, 143_994.0, 77_033.0],
        [
            "energy 0.12856053746613746\n\
             spring 0 1 0.42070060045408864 2.0936778512645042\n\
             spring 1 2 0.44162445938249717 2.46721491570446\n\
             spring 2 3 0.651262585971536 2.533052362415552\n\
             pull 0 2 -0.010698247044127137 0.0\n\
             pull 1 3 -0.015729215093987642 0.0\n",
            "energy 0.051913147312898554\n\
             spring 0 1 0.42070060045408864 2.26035757084015\n\
             spring 1 2 0.44162445938249717 3.2005165648003886\n\
             spring 2 3 0.651262585971536 3.198175041691234\n\
             spring 0 2 0.05487859313440687 5.002361301782619\n\
             pull 0 2 -0.010071374000877407 0.0\n\
             spring 1 3 0.044208348443203566 5.637990576544031\n\
             pull 1 3 -0.006957830922210728 0.0\n",
        ],
        [
            [
                1.121_383_369_475_02,
                2.458_644_025_808_31,
                3.811_858_233_925_22,
            ],
            [
                1.156_878_690_603_50,
                2.647_135_601_606_43,
                4.140_374_818_996_46,
            ],
        ],
    );
    let rows = report["results"].as_array().unwrap();
    for (row, change) in rows.iter().zip([-0.342, -0.235]) {
        let found = row["channels"][0]["fourth_order_of_bends"]["ln_factor"]
            .as_f64()
            .unwrap();
        assert!((found - change).abs() < 0.03, "{change}: {row}");
        let harmonic = row["classical_rate_per_s"].as_f64().unwrap().ln() - found;
        let off = row["ln_rate"].as_f64().unwrap() - harmonic - change;
        assert!(off.abs() < 0.04, "{off}: {row}");
    }
}

/// H-C-C-F on springs, with real masses. Its path tunnels more in the cold, and between the two
/// temperatures it passes the limit above which the change is in the error only.
#[test]
fn a_light_molecule_has_the_fourth_order_in_its_rate_only_where_it_tunnels_little() {
    let report = four_atoms(
        "linear-light-four-atoms",
        ["H", "C", "C", "F"],
        [1.007_83, 12.0, 12.0, 18.9984],
        [
            "energy 0.1028422222222222\n\
             spring 0 1 0.38 1.9736842105263157\n\
             spring 1 2 0.95 2.23578947368421\n\
             spring 2 3 0.45 2.391111111111111\n\
             pull 0 2 -0.01 0.0\n\
             pull 1 3 -0.013 0.0\n",
            "energy 0.12201115497076025\n\
             spring 0 1 0.38 2.2157894736842105\n\
             spring 1 2 0.95 2.469122807017544\n\
             spring 2 3 0.45 2.614444444444444\n\
             spring 0 2 0.05 4.55\n\
             pull 0 2 -0.013 0.0\n\
             spring 1 3 0.03 4.95\n\
             pull 1 3 -0.01 0.0\n",
        ],
        [
            [
                1.058_354_421_806,
                2.254_294_918_446_78,
                3.534_903_768_832_04,
            ],
            [
                1.137_731_003_441_45,
                2.407_756_309_608_65,
                3.757_158_197_411_3,
            ],
        ],
    );
    let height = report["molecule"]["crossing_height_kcal_mol"]
        .as_f64()
        .unwrap()
        / 627.509_474_063_1;
    let rows = report["results"].as_array().unwrap();
    // ln k of the classical motion with harmonic bends, from the Hessians of the springs without
    // the code of this crate.
    for (row, (is_below, harmonic)) in rows.iter().zip([(true, 14.3116), (false, 8.8935)]) {
        let temperature = row["temperature_k"].as_f64().unwrap();
        let tunnelling = height / (KB * temperature) - row["action"].as_f64().unwrap();
        assert_eq!(tunnelling < 3.0, is_below, "{tunnelling}");
        let found = &row["channels"][0]["fourth_order_of_bends"];
        let number = |name: &str| found[name].as_f64().unwrap_or_else(|| panic!("{row}"));
        let parts = [number("reactant"), number("crossing")];
        let [sum, sizes] = [parts[0] + parts[1], parts[0].abs() + parts[1].abs()];
        assert!(sum < -0.2, "{found}");
        let [in_rate, in_error] = if is_below {
            [sum, 0.0]
        } else {
            [0.0, sum.abs()]
        };
        assert!((number("ln_factor") - in_rate).abs() < 1e-12, "{found}");
        assert!(
            (number("ln_error") - 0.3 * sizes - in_error).abs() < 1e-12,
            "{found}"
        );
        let says = row["warning"].as_str().unwrap();
        assert_eq!(says.contains("The rate has it"), is_below, "{says}");
        assert_eq!(
            says.contains("The rate does not have it"),
            !is_below,
            "{says}"
        );
        let classical = row["classical_rate_per_s"].as_f64().unwrap().ln();
        assert!((classical - in_rate - harmonic).abs() < 1e-3, "{classical}");
    }
}
