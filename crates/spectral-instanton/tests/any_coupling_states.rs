//! The `any-coupling` command for models with many coordinates.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Value};

const BATH: &str = include_str!("../examples/config/any-coupling-bath.toml");
const DRIVING_FORCE: &str = "driving_force_kcal_mol = 0.0";
const FACTORS: &str = "coupling_factors = [0.1, 1.0, 2.51, 3.16]";

fn any_coupling(config: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("any-coupling")
        .arg(config)
        .args(arguments)
        .output()
        .expect("run spectral-instanton")
}

fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("any-coupling-{name}"));
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

/// The shipped bath with some of its lines replaced.
fn bath(name: &str, changes: &[(&str, &str)]) -> PathBuf {
    let mut text = BATH.to_string();
    for (old, new) in changes {
        assert!(text.contains(old), "{old} is not in the shipped file");
        text = text.replace(old, new);
    }
    let path = folder(name).join("config.toml");
    std::fs::write(&path, text).unwrap();
    path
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

/// The exact rates are those of the hierarchical equations of motion in the supporting
/// information of Lawrence, Fletcher, Lindoy and Manolopoulos, doi:10.1063/1.5116800.
#[test]
fn the_shipped_bath_has_the_exact_rates_inside_its_error_bars() {
    let output = any_coupling(&bath("shipped", &[]), &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["model"], "spin-boson");
    assert_eq!(report["modes"], 14);
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), 4);
    for (row, exact) in rows.iter().zip([-8.00, -5.98, -5.10, -4.84]) {
        assert_eq!(row["status"], "ok", "{row}");
        let error = number(row, "log10_error");
        let distance = (number(row, "log10_reduced_rate") - exact).abs();
        assert!(distance < error && error < 0.3, "{row}");
        assert_eq!(row["golden_rule_method"], "exact");
        let parts = row["errors"].as_object().unwrap().values();
        let squares: f64 = parts.map(|part| part.as_f64().unwrap().powi(2)).sum();
        assert!((squares.sqrt() / error - 1.0).abs() < 1e-12, "{row}");
    }
    // The golden rule at a weak coupling, and between the limits at a strong one.
    assert!(number(&rows[0], "adiabatic_weight") < 1e-3);
    assert!(number(&rows[0], "log10_error") < 0.01);
    for key in ["log10_golden_rule", "log10_lower_surface"] {
        assert!(number(&rows[3], "log10_reduced_rate") < number(&rows[3], key) + 0.2);
    }
}

/// The shipped bath with a Debye density in place of the damped oscillator. `parts` are its
/// reorganization energy, driving force and cutoff in units of `k_B T`.
fn debye(name: &str, modes: usize, parts: [f64; 3], factors: &[f64]) -> Value {
    report(&any_coupling(
        &debye_bath(name, modes, parts, factors, ""),
        &[],
    ))
}

/// The configuration of that bath, with `more` keys at the top level.
fn debye_bath(name: &str, modes: usize, parts: [f64; 3], factors: &[f64], more: &str) -> PathBuf {
    let [reorganization, force] = [0, 1].map(|k| parts[k] * 35.769677 / 60.0);
    let changes = [
        ("modes = 14", format!("modes = {modes}")),
        (
            "reorganization_energy_kcal_mol = 35.769677",
            format!("reorganization_energy_kcal_mol = {reorganization}"),
        ),
        (
            DRIVING_FORCE,
            format!("driving_force_kcal_mol = {force:.6}"),
        ),
        (
            "oscillator_cm1 = 834.04176\nfriction_cm1 = 834.04176",
            format!("cutoff_cm1 = {}", parts[2] * 208.51044),
        ),
        (FACTORS, format!("coupling_factors = {factors:?}\n{more}")),
    ];
    let changes: Vec<_> = changes.iter().map(|(old, new)| (*old, &new[..])).collect();
    bath(name, &changes)
}

/// The bath has modes faster than the electron without end. The exact rates are from
/// hierarchical equations of motion.
#[test]
fn a_debye_bath_has_its_exact_rates_inside_the_error_bars() {
    let factors = [-1.0, 0.0, 0.25, 0.5, 0.75].map(|log| 10_f64.powf(log));
    let report = debye("debye", 20, [40.0, 0.0, 1.0], &factors);
    let exact = [-6.338, -4.364, -3.891, -3.381, -2.7184];
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), exact.len());
    for (row, exact) in rows.iter().zip(exact) {
        assert_eq!(row["status"], "ok", "{row}");
        let distance = (number(row, "log10_reduced_rate") - exact).abs();
        assert!(distance < number(row, "log10_error"), "{exact}: {row}");
        let share = number(row, "fast_mode_share");
        assert!(share > 0.02 && share < 0.2, "{row}");
        assert!(number(row, "fast_mode_factor") < 1.0);
    }
    // With the growth of the lower surface alone it is 0.19 too large.
    let distance = number(&rows[1], "log10_reduced_rate") - exact[1];
    assert!(distance.abs() < 0.13, "{distance}");
    assert!(number(&rows[1], "log10_thermal_growth") > 0.05);
}

/// Bath S3 of the manual. The one-surface rates with all modes are those of the paper.
#[test]
fn fast_modes_stay_on_the_lower_surface_only_when_asked() {
    let factors = [-0.75, 0.125].map(|log| 10_f64.powf(log));
    let run = |name: &str, more: &str| {
        let config = debye_bath(name, 14, [39.8, 3.5, 2.6], &factors, more);
        report(&any_coupling(&config, &[]))
    };
    let split = run("fast-left-out", "");
    let named = run("fast-left-out-named", "keep_fast_modes = false");
    let kept = run("fast-kept", "keep_fast_modes = true");
    assert_eq!(split["keep_fast_modes"], false);
    assert_eq!(kept["keep_fast_modes"], true);
    for (row, [slow, all]) in [[-1.9262, -1.3911], [-1.9229, -1.0826]].iter().enumerate() {
        let [split, named, kept] = [&split, &named, &kept].map(|report| &report["results"][row]);
        assert!(
            (number(split, "log10_lower_surface") - slow).abs() < 1e-3,
            "{split}"
        );
        assert!(
            (number(kept, "log10_lower_surface") - all).abs() < 1e-3,
            "{kept}"
        );
        assert_eq!(split["log10_reduced_rate"], named["log10_reduced_rate"]);

        let line = number(split, "fast_modes_from_cm1");
        let left_out = split["fast_modes_left_out_cm1"].as_array().unwrap();
        assert_eq!(left_out.len(), 3, "{split}");
        assert!(left_out.iter().all(|w| w.as_f64().unwrap() > line));

        assert!(kept["fast_modes_from_cm1"].is_null(), "{kept}");
        assert_eq!(kept["fast_modes_left_out_cm1"], json!([]));
        assert_eq!(number(kept, "fast_mode_share"), 0.0);
        assert_eq!(number(kept, "fast_mode_factor"), 1.0);
    }
    // The error has the whole change of the rate, and refuses the row where that is too much.
    let [split, weak, strong] = [
        &split["results"][0],
        &kept["results"][0],
        &kept["results"][1],
    ];
    let change = number(weak, "log10_reduced_rate") - number(split, "log10_reduced_rate");
    assert!((number(&weak["errors"], "fast_modes") - change.abs()).abs() < 1e-9);
    assert_eq!(strong["status"], "refused");
    let reason = strong["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("keep the fast modes"), "{reason}");
}

/// The golden rule grows too much with the coupling for particles that cross by heat, and the
/// correction of that holds with all modes too. Without it the rate is 7 % higher.
#[test]
fn the_joined_rate_with_all_modes_has_no_false_growth() {
    let config = debye_bath(
        "fast-kept-growth",
        20,
        [40.0, 0.0, 1.0],
        &[10_f64.powf(0.25)],
        "keep_fast_modes = true",
    );
    let report = report(&any_coupling(&config, &[]));
    let row = &report["results"][0];
    assert!(number(row, "log10_thermal_growth") > 0.03, "{row}");
    let distance = number(row, "log10_reduced_rate") + 3.5857;
    assert!(distance.abs() < 0.01, "{row}");
}

#[test]
fn the_table_names_the_fast_modes_that_were_left_out() {
    for (name, more, count) in [
        ("fast-table", "", 3),
        ("fast-table-kept", "keep_fast_modes = true", 0),
    ] {
        let config = debye_bath(name, 14, [39.8, 3.5, 2.6], &[0.1778], more);
        let output = any_coupling(&config, &["--format", "csv"]);
        let table = String::from_utf8(output.stdout).unwrap();
        let mut rows = csv::Reader::from_reader(table.as_bytes());
        let names = rows.headers().unwrap().clone();
        let row = rows.records().next().unwrap().unwrap();
        let cell = |name: &str| &row[names.iter().position(|own| own == name).unwrap()];
        let left_out = cell("fast_modes_left_out_cm1").split_whitespace();
        assert_eq!(left_out.count(), count, "{table}");
        assert_eq!(cell("keep_fast_modes"), (count == 0).to_string());
    }
}

#[test]
fn the_rate_settles_with_the_number_of_modes() {
    let [few, many] = [14, 24].map(|modes| {
        let name = format!("debye-{modes}");
        debye(&name, modes, [40.0, 0.0, 1.0], &[1e-3, 1.0, 1.778])
    });
    for row in 0..3 {
        let [few, many] = [&few, &many].map(|report| &report["results"][row]);
        let [a, b] = [few, many].map(|row| number(row, "log10_reduced_rate"));
        assert!((a - b).abs() < 0.03, "{a} {b}");
    }
    // The golden rule of the whole bath at a weak coupling.
    let row = &many["results"][0];
    let golden = number(row, "log10_golden_rule");
    assert!((number(row, "log10_reduced_rate") - golden).abs() < 1e-4);
    assert!(number(row, "fast_mode_factor") < 0.95, "{row}");
}

#[test]
fn a_row_without_a_useful_error_is_refused() {
    // log10(k beta hbar) from the hierarchical equations of motion. Another line between fast and
    // slow modes leaves less than 2 k_B T of a barrier in the first bath.
    for (name, parts, factor, exact) in [
        ("moved-line", [50.0, 20.0, 2.0], 1.778, -1.302),
        ("half-the-cutoff", [50.0, 10.0, 4.0], 2.4, -1.548),
    ] {
        let report = debye(name, 14, parts, &[factor]);
        let row = &report["results"][0];
        assert_eq!(row["status"], "ok", "{row}");
        let distance = (number(row, "log10_reduced_rate") - exact).abs();
        assert!(distance < number(row, "log10_error"), "{row}");
    }

    let report = debye("wide-error", 14, [50.0, 10.0, 8.0], &[3.2]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "refused");
    assert!(row["rate_per_s"].is_null() && row["log10_error"].is_null());
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("the estimated error of the log10"),
        "{reason}"
    );
}

/// Two wells of one coordinate at plus and minus four times their width as a file of diabatic
/// states.
fn double_well(name: &str, crossings: Value, temperature: f64, factors: &[f64]) -> PathBuf {
    wells(name, 4.0, 0.0, crossings, temperature, factors)
}

/// Two wells at plus and minus `half_distance` widths. The one of the reactant has the fourth
/// power with the coefficient `quartic`, in units of the width and the frequency.
fn wells(
    name: &str,
    half_distance: f64,
    quartic: f64,
    crossings: Value,
    temperature: f64,
    factors: &[f64],
) -> PathBuf {
    let frequency = 0.005;
    let stiffness = 1_822.888_486 * frequency * frequency;
    let per_width = (1_822.888_486_f64 * frequency).sqrt();
    let centre = half_distance / per_width;
    let well = |name: &str, side: f64| {
        json!({
            "name": name,
            "energy_hartree": [
                {"coefficient": 0.5 * stiffness, "powers": {"x": 2}},
                {"coefficient": -side * stiffness * centre, "powers": {"x": 1}},
                {"coefficient": 0.5 * stiffness * centre * centre},
            ],
            "minima_bohr": [[side * centre]],
        })
    };
    let mut reactant = well("a", -1.0);
    if quartic != 0.0 {
        let scale = quartic * frequency * per_width.powi(4);
        let terms = reactant["energy_hartree"].as_array_mut().unwrap();
        for (power, share) in [1.0, 4.0, 6.0, 4.0, 1.0].iter().enumerate() {
            let coefficient = scale * share * centre.powi(4 - power as i32);
            terms.push(json!({"coefficient": coefficient, "powers": {"x": power}}));
        }
    }
    let file = json!({
        "coordinates": ["x"],
        "states": [reactant, well("b", 1.0)],
        "couplings": [{
            "between": ["a", "b"],
            "energy_hartree": [{"coefficient": frequency}],
            "crossings_bohr": crossings,
        }],
    });
    let folder = folder(name);
    std::fs::write(folder.join("states.json"), file.to_string()).unwrap();
    let config = folder.join("config.toml");
    let text = format!(
        "temperatures = [{temperature}]\ncoupling_factors = {factors:?}\n\
         [system]\nname = \"{name}\"\n\
         [model]\nkind = \"diabatic\"\nmasses_amu = [1.0]\n\
         [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
         reactant = \"a\"\nproduct = \"b\"\n"
    );
    std::fs::write(&config, text).unwrap();
    config
}

/// The exact rates are those of the command for a model with one coordinate, over the
/// harmonic partition function of the reactant on the lower surface.
#[test]
fn a_double_well_from_a_file_has_its_exact_rates_at_all_couplings() {
    let temperature = 0.005 / (6.0 * 3.166_811_563e-6);
    let factors = [1e-4, 0.25, 0.5, 1.0, 3.0, 5.0];
    let config = double_well("double-well", json!([[0.0]]), temperature, &factors);
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["states"]["crossings"].as_array().unwrap().len(), 1);
    let rows = report["results"].as_array().unwrap();
    let exact = [-19.628, -12.825, -12.200, -11.506, -9.621, -7.532];
    // Without a fast mode the lower surface has all of the states.
    for row in rows {
        assert_eq!(number(row, "fast_mode_share"), 0.0);
        assert_eq!(number(row, "fast_mode_factor"), 1.0);
        assert_eq!(number(&row["errors"], "fast_modes"), 0.0);
    }
    assert_eq!(rows.len(), exact.len());
    for (row, exact) in rows.iter().zip(exact) {
        assert!(number(row, "mean_field_crossover_ratio") > 1.0);
        let distance = number(row, "log10_mean_field_coupled_reactant") - exact;
        assert!(distance.abs() < 0.05, "{exact}: {row}");
    }
    for (row, exact) in rows.iter().zip(exact) {
        assert_eq!(row["status"], "ok", "{row}");
        let error = number(row, "log10_error");
        let distance = (number(row, "log10_reduced_rate") - exact).abs();
        assert!(distance < error && error < 0.3, "{exact}: {row}");
        assert!(distance < 0.03, "{exact}: {row}");
    }
}

/// The rates of the first four couplings are those of the paper, arXiv:2506.20852.
#[test]
fn the_mean_field_rate_is_the_published_one_and_ends_at_its_crossover() {
    let factors = (FACTORS, "coupling_factors = [0.1, 1.0, 2.51, 3.16, 5.0]");
    let report = report(&any_coupling(&bath("mean-field", &[factors]), &[]));
    let rows = report["results"].as_array().unwrap();
    for (row, published) in rows.iter().zip([-8.05, -6.02, -5.06, -4.74]) {
        let distance = number(row, "log10_mean_field") - published;
        assert!(distance.abs() < 0.0101, "{published}: {row}");
        assert!(number(row, "mean_field_error") < 0.002);
        assert!(number(row, "mean_field_crossover_ratio") > 1.0);
        assert!(row["mean_field_refusal"].is_null());
    }
    let above = &rows[4];
    assert_eq!(above["status"], "ok");
    assert!(above["log10_mean_field"].is_null());
    assert!(number(above, "mean_field_crossover_ratio") < 1.0);
    let reason = above["mean_field_refusal"].as_str().unwrap();
    assert!(reason.contains("above the crossover"), "{reason}");
}

/// The golden rule of two parabolas is known in closed form. For a narrow and cold well the
/// instanton is 0.056 below it with the integral to half a period, where 6 % of the correlation
/// function is left, and 0.033 with the end that fades out.
#[test]
fn a_narrow_cold_well_has_the_golden_rule_of_its_parabolas() {
    let temperature = 0.005 / (4.4 * 3.166_811_563e-6);
    let config = wells("narrow", 1.75, 0.0, json!([[0.0]]), temperature, &[0.02]);
    let output = any_coupling(&config, &[]);
    let row = &report(&output)["results"][0];
    assert_eq!(row["golden_rule_method"], "time-integral");
    let per_coupling = 2.0 * (0.02_f64 / 1e-4).log10();
    let golden = number(row, "log10_golden_rule") - per_coupling;
    assert!((golden + 9.1230).abs() < 5e-4, "{row}");
    let to_half_a_period = number(row, "log10_reduced_rate") - per_coupling + 9.0996;
    assert!(to_half_a_period.abs() < number(row, "log10_error"), "{row}");
    // One vibration always comes back.
    assert!((number(row, "correlation_return") - 1.0).abs() < 0.01);
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.starts_with("100 % of the correlation"), "{warning}");
}

/// The harmonic surfaces are not those of the states, so the rate stays the instanton.
#[test]
fn states_that_are_not_quadratic_keep_the_instanton() {
    let temperature = 0.005 / (4.4 * 3.166_811_563e-6);
    let config = wells("quartic", 1.75, 0.01, json!([[0.0]]), temperature, &[0.02]);
    let output = any_coupling(&config, &["--format", "csv"]);
    let table = String::from_utf8(output.stdout).unwrap();
    let mut rows = csv::Reader::from_reader(table.as_bytes());
    let names = rows.headers().unwrap().clone();
    let row = rows.records().next().unwrap().unwrap();
    let cell = |name: &str| &row[names.iter().position(|own| own == name).unwrap()];
    assert_eq!(cell("golden_rule_method"), "instanton", "{table}");
    let error: f64 = cell("error_golden_rule").parse().unwrap();
    assert!(error > 0.05, "{table}");
    assert!(cell("correlation_return").parse::<f64>().unwrap() > 0.5);
    assert!(cell("warning").contains("comes back"), "{table}");
}

/// The bath of 14 vibrations opens the gap, and one more with the frequency `k_B T` moves the
/// coupling alone, by 0.4 of its value as the root of the mean square. The exact rates are from
/// hierarchical equations of motion.
#[test]
fn a_vibration_that_moves_the_coupling_alone_is_in_the_error() {
    let path = folder("moving-coupling").join("config.toml");
    let file = Path::new(env!("CARGO_MANIFEST_DIR"));
    let file = file.join("testdata/bath_with_a_moving_coupling.json");
    let masses = [1.0; 15];
    let text = format!(
        r#"
            schema_version = 1
            temperatures = [300.0]
            coupling_factors = [0.1, 1.0, 2.0, 3.0]
            [system]
            name = "bath with one more vibration that moves the coupling"
            [model]
            kind = "diabatic"
            masses_amu = {masses:?}
            [model.states]
            kind = "polynomial"
            file = {file:?}
            reactant = "r"
            product = "p"
        "#
    );
    std::fs::write(&path, text).unwrap();
    let report = report(&any_coupling(&path, &[]));
    let rows = report["results"].as_array().unwrap();
    let exact = [-5.548, -3.562, -2.914, -2.419];
    assert_eq!(rows.len(), exact.len());
    for (row, exact) in rows.iter().zip(exact) {
        let off = number(row, "log10_reduced_rate") - exact;
        assert!(off.abs() < number(row, "log10_error"), "{exact} {row}");
    }
    // The golden rule at the hop is too small by the mean square of the coupling.
    let change = number(&rows[0]["errors"], "coupling_change");
    assert!((change - 1.16_f64.log10()).abs() < 1e-3, "{change}");
    let off = exact[0] - number(&rows[0], "log10_reduced_rate");
    assert!(off > 0.5 * change, "{off} {change}");
}

#[test]
fn the_sign_of_the_coupling_does_not_matter() {
    let factors = (FACTORS, "coupling_factors = [0.1, 1.0]");
    let sign = ("coupling_cm1 = 208.51044", "coupling_cm1 = -208.51044");
    let [plus, minus] = [bath("plus", &[factors]), bath("minus", &[factors, sign])]
        .map(|config| report(&any_coupling(&config, &[])));
    for row in 0..2 {
        let [plus, minus] = [&plus, &minus].map(|report| &report["results"][row]);
        for key in [
            "log10_reduced_rate",
            "log10_error",
            "coupling_cm1",
            "log10_mean_field",
        ] {
            assert_eq!(number(plus, key), number(minus, key), "{key}");
        }
    }
}

#[test]
fn a_row_without_one_of_the_limits_is_refused() {
    let config = bath("no-barrier", &[(FACTORS, "coupling_factors = [40.0]")]);
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(3));
    let row = &report(&output)["results"][0];
    assert_eq!(row["status"], "refused");
    assert!(row["rate_per_s"].is_null() && row["log10_error"].is_null());
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("no "), "{reason}");
    assert!(number(row, "log10_golden_rule") < 0.0);

    let inverted = [
        (DRIVING_FORCE, "driving_force_kcal_mol = 50.0"),
        (FACTORS, "coupling_factors = [0.1]"),
    ];
    let output = any_coupling(&bath("inverted", &inverted), &["--format", "csv"]);
    assert_eq!(output.status.code(), Some(3));
    let table = String::from_utf8_lossy(&output.stdout);
    assert!(table.starts_with("system,command,model,modes,temperature_k,coupling_factor"));
    assert!(table.contains("inverted regime"), "{table}");
}

/// The exact rate is from hierarchical equations of
/// motion.
#[test]
fn a_low_barrier_of_many_modes_has_its_exact_rate_inside_the_error() {
    let report = debye("low-barrier", 14, [40.0, 10.0, 4.0], &[5.62]);
    let rows = report["results"].as_array().unwrap();
    for (row, exact) in rows.iter().zip([-0.325]) {
        assert_eq!(row["status"], "ok", "{row}");
        assert_eq!(row["lower_surface_method"], "low-barrier", "{row}");
        let distance = (number(row, "log10_reduced_rate") - exact).abs();
        assert!(distance < number(row, "log10_error"), "{exact}: {row}");
    }
}

/// A well whose crossing is less than 2 `k_B T` above its bottom, with an open product. At a weak
/// coupling the harmonic formula for the sharp top made the rate 83 times too low. The exact rates
/// are the exact golden rule, and the decay of each level of the well with both states on a grid.
#[test]
fn a_weak_coupling_over_a_low_barrier_has_its_golden_rule() {
    let term = |coefficient: f64, power: i32| {
        json!({
            "coefficient": coefficient,
            "powers": if power == 0 { json!({}) } else { json!({ "x": power }) },
        })
    };
    let file = json!({
        "coordinates": ["x"],
        "states": [
            {
                "name": "well",
                "energy_hartree": [
                    term(0.11885891010023655, 2),
                    term(0.0008723372288064898, 3),
                    term(0.02139460381804258, 4),
                ],
                "minima_bohr": [[0.0]],
            },
            {
                "name": "open",
                "energy_hartree": [
                    term(0.016154789470816, 0),
                    term(0.09074835303338352, 1),
                    term(0.006431447528180779, 2),
                    term(0.01432503216779149, 3),
                ],
            },
        ],
        "couplings": [{
            "between": ["well", "open"],
            "energy_hartree": [{ "coefficient": 4e-4 }],
            "crossings_bohr": [[-0.1496552201500181]],
        }],
    });
    let folder = folder("weak-over-a-low-barrier");
    std::fs::write(folder.join("states.json"), file.to_string()).unwrap();
    let config = folder.join("config.toml");
    let text = "temperatures = [1000.0]\ncoupling_factors = [0.001, 1.0, 4.0]\n\
                [system]\nname = \"weak coupling over a low barrier\"\n\
                [model]\nkind = \"diabatic\"\nmasses_amu = [1.0071927]\n\
                [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
                reactant = \"well\"\nproduct = \"open\"\n";
    std::fs::write(&config, text).unwrap();
    let report = report(&any_coupling(&config, &[]));
    let rows = report["results"].as_array().unwrap();
    let exact = [(-8.2914, 0.001), (-2.292, 0.02), (-1.095, 0.1)];
    assert_eq!(rows.len(), exact.len());
    for (row, (exact, largest)) in rows.iter().zip(exact) {
        assert_eq!(row["lower_surface_method"], "low-barrier", "{row}");
        let off = number(row, "log10_reduced_rate") - exact;
        assert!(off.abs() < largest, "{off} {row}");
        assert!(off.abs() < number(row, "log10_error"), "{off} {row}");
    }
}

/// The shipped states with a crossing next to a barrier, with the tilt of the wells and the
/// minima that count.
fn beside_barrier(name: &str, tilt: f64, minima: Value, temperature: f64) -> PathBuf {
    let mut file: Value =
        serde_json::from_str(include_str!("../testdata/model_beside_barrier.json")).unwrap();
    let state = &mut file["states"][0];
    state["energy_hartree"][1]["coefficient"] = json!(tilt);
    state["minima_bohr"] = minima;
    let folder = folder(name);
    std::fs::write(folder.join("states.json"), file.to_string()).unwrap();
    let config = folder.join("config.toml");
    let text = format!(
        "temperatures = [{temperature}]\n[system]\nname = \"{name}\"\n\
         [model]\nkind = \"diabatic\"\nmasses_amu = [1.0071927]\n\
         [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
         reactant = \"two wells\"\nproduct = \"repulsive\"\n"
    );
    std::fs::write(&config, text).unwrap();
    config
}

/// A harmonic well and a line that falls to an open product, with a coupling that grows
/// across the path. The mode across has 1.3 at the saddle and 3 in the well, in units of the
/// frequency along it.
fn stiffening_mode(name: &str, betas: &[f64]) -> PathBuf {
    let frequency = 0.005;
    let mass: f64 = 1_822.888_486;
    let length = 1.0 / (mass * frequency).sqrt();
    let term = |value: f64, name: &str, power: i32| {
        json!({
            "coefficient": value * frequency / length.powi(power),
            "powers": if power == 0 { json!({}) } else { json!({ name: power }) },
        })
    };
    let [crossing, fall, across] = [4.0, 3.5, 3.0];
    let bend = term(0.5 * across * across, "y", 2);
    let height = 0.5 * crossing * crossing + fall * crossing;
    let file = json!({
        "coordinates": ["x", "y"],
        "states": [
            {
                "name": "a",
                "energy_hartree": [term(0.5, "x", 2), bend],
                "minima_bohr": [[0.0, 0.0]],
            },
            {
                "name": "b",
                "energy_hartree": [term(height, "x", 0), term(-fall, "x", 1), bend],
            },
        ],
        "couplings": [{
            "between": ["a", "b"],
            "energy_hartree": [term(2.5, "y", 0), term(3.66, "y", 2)],
            "crossings_bohr": [[crossing * length, 0.0]],
        }],
    });
    let folder = folder(name);
    std::fs::write(folder.join("states.json"), file.to_string()).unwrap();
    let temperatures: Vec<f64> = betas
        .iter()
        .map(|beta| frequency / (beta * 3.166_811_563e-6))
        .collect();
    let config = folder.join("config.toml");
    let text = format!(
        "temperatures = {temperatures:?}\ncoupling_factors = [1.0]\n\
         [system]\nname = \"{name}\"\n\
         [model]\nkind = \"diabatic\"\nmasses_amu = [1.0, 1.0]\n\
         [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
         reactant = \"a\"\nproduct = \"b\"\n"
    );
    std::fs::write(&config, text).unwrap();
    config
}

/// The exact rates are from the scattering of both states in both coordinates, over the levels
/// of the well. The outgoing waves are off, so these are the errors of the joined rate.
#[test]
fn a_mode_that_stiffens_along_the_orbit_has_its_exact_rates_inside_the_error_bars() {
    let exact = [
        (2.4825, -5.548),
        (2.8962, -6.221),
        (3.0341, -6.436),
        (3.1720, -6.645),
        (3.3099, -6.848),
    ];
    let config = stiffening_mode("stiffening-mode", &exact.map(|(beta, _)| beta));
    let text = std::fs::read_to_string(&config).unwrap();
    let text = text.replace("[model.states]", "outgoing_waves = false\n[model.states]");
    std::fs::write(&config, text).unwrap();
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), exact.len());
    for (row, (_, exact)) in rows.iter().zip(exact) {
        assert_eq!(row["rate_method"], "joined", "{row}");
        let warning = row["warning"].as_str().unwrap();
        assert!(warning.contains("outgoing_waves is off"), "{row}");
        assert_eq!(row["lower_surface_method"], "uniform-instanton", "{row}");
        let error = number(row, "log10_error");
        let distance = (number(row, "log10_reduced_rate") - exact).abs();
        assert!(distance < error && error < 0.4, "{exact}: {row}");
        // Up to 1.2 times the inverse crossover temperature the rate goes over to that of
        // the own orbit at 1.22, which lies farther below the exact ones than the shared orbits:
        // up to 0.108, well inside the bars of 0.24 to 0.38. In return the rate has no step there.
        assert!(distance < 0.11, "{exact}: {row}");
    }
}

/// The exact values are `ln` of the thermal mean of the rates at which the levels of the closed well
/// decay, from the separate program of the tests of the outgoing waves. The scattering would open the
/// well, which lowers the rate by up to 12 % here.
#[test]
fn levels_of_a_mode_that_stiffens_have_their_exact_rates() {
    let exact = [
        (2.4825, 19.350_f64),
        (2.8962, 17.679),
        (3.0341, 17.142),
        (3.1720, 16.618),
        (3.3099, 16.107),
    ];
    let config = stiffening_mode("stiffening-levels", &exact.map(|(beta, _)| beta));
    let report = report(&any_coupling(&config, &[]));
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), exact.len());
    for (row, (_, ln_exact)) in rows.iter().zip(exact) {
        assert!(number(row, "adiabatic_weight") > 0.7, "{row}");
        assert_eq!(row["status"], "ok", "{row}");
        assert_eq!(row["rate_method"], "outgoing-waves", "{row}");
        let [away, error] = away_from(row, ln_exact.exp());
        assert!(away.abs() < error && error < 0.6, "{away} {row}");
    }
}

/// The rate would miss the other wells of the reactant without a word.
#[test]
fn a_reactant_with_several_minima_is_refused() {
    let config = beside_barrier("several-minima", 0.005, json!([[-2.0], [2.0]]), 315.775);
    let output = any_coupling(&config, &[]);
    let errors = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{errors}");
    assert!(output.stdout.is_empty());
    assert!(errors.contains("the reactant has 2 minima"), "{errors}");
}

/// The exact rates are from the levels of the well and the transmission through the lower surface.
/// The barrier between the wells limits them, and the second well is in equilibrium. The orbit on
/// the lower surface takes thousands of cosines here, and its determinant has no digit.
#[test]
fn a_crossing_beside_a_barrier_has_its_exact_rate_inside_the_error_bar() {
    for (temperature, status, exact) in [
        (200.0, "ok", -22.480),
        (250.0, "ok", -22.122),
        (280.0, "approximate", -21.415),
        (315.775, "approximate", -20.044),
    ] {
        let config = beside_barrier("both-limits", 0.005, json!([[-2.0]]), temperature);
        let output = any_coupling(&config, &[]);
        assert_eq!(output.status.code(), Some(0));
        let report = report(&output);
        let row = &report["results"][0];
        assert_eq!(row["status"], status, "{row}");
        assert_eq!(row["lower_surface_method"], "from-limit", "{row}");
        assert!(number(row, "adiabatic_weight") > 0.95, "{row}");
        let distance = (number(row, "log10_reduced_rate") - exact).abs();
        let error = number(row, "log10_error");
        assert!(distance < error && error < 0.5, "{exact}: {row}");
        let warning = row["warning"].as_str().unwrap_or_default();
        let merging = warning.contains("paths merge");
        assert_eq!(merging, status == "approximate", "{row}");
        // The file does not list the higher well, which has no part of the population.
        assert!(warning.contains("also has a well at [1.93"), "{row}");
    }
}

/// The further well is lower than the listed one and has 58 % of the population. The exact rate is
/// from the transmission through the lower surface over the levels of both wells.
#[test]
fn a_lower_well_that_the_file_does_not_list_is_in_the_error() {
    let config = beside_barrier("lower-well", -5e-5, json!([[-2.0]]), 200.0);
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    let row = &report["results"][0];
    assert_eq!(row["status"], "approximate", "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("also has a well at [2.00"), "{warning}");
    let distance = (number(row, "log10_reduced_rate") + 19.168).abs();
    let error = number(row, "log10_error");
    assert!(distance < error && error < 0.5, "{row}");
    assert!(number(&row["errors"], "reactant") > 0.3, "{row}");
}

/// It has nearly all of the population, so nothing is left of the rate of the listed one.
#[test]
fn a_much_lower_well_that_the_file_does_not_list_leaves_no_rate() {
    let config = beside_barrier("much-lower-well", -0.005, json!([[-2.0]]), 200.0);
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(3));
    let report = report(&output);
    let row = &report["results"][0];
    assert_eq!(row["status"], "refused");
    assert!(row["rate_per_s"].is_null());
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("also has a well at [2.06"), "{reason}");
}

/// Adds a vibration `y` to a model with the coordinate `x`. `mixed` is the coefficient of `x y^2` in
/// the product.
fn with_vibration(config: &Path, mixed: f64) {
    let states = config.with_file_name("states.json");
    let mut file: Value = serde_json::from_str(&std::fs::read_to_string(&states).unwrap()).unwrap();
    file["coordinates"] = json!(["x", "y"]);
    for state in file["states"].as_array_mut().unwrap() {
        let across = json!({ "coefficient": 0.05, "powers": { "y": 2 } });
        state["energy_hartree"].as_array_mut().unwrap().push(across);
        if let Some(minima) = state.get_mut("minima_bohr") {
            minima[0].as_array_mut().unwrap().push(json!(0.0));
        }
    }
    if mixed != 0.0 {
        let term = json!({ "coefficient": mixed, "powers": { "x": 1, "y": 2 } });
        let product = file["states"].as_array_mut().unwrap();
        let product = product
            .iter_mut()
            .find(|state| state.get("minima_bohr").is_none());
        let terms = product.unwrap()["energy_hartree"].as_array_mut();
        terms.unwrap().push(term);
    }
    let crossing = &mut file["couplings"][0]["crossings_bohr"][0];
    crossing.as_array_mut().unwrap().push(json!(0.0));
    std::fs::write(&states, file.to_string()).unwrap();
    let text = std::fs::read_to_string(config).unwrap();
    let (before, masses) = text.split_once("masses_amu = [").unwrap();
    let (mass, after) = masses.split_once(']').unwrap();
    let text = format!("{before}masses_amu = [{mass}, 1.0071927]{after}");
    std::fs::write(config, text).unwrap();
}

/// The file lists the lowest well. The reaction goes over a barrier of 10 kcal/mol to the others
/// first, and the path from the listed well alone was 5.6 powers of ten too low at the weak coupling.
#[test]
fn wells_that_the_reaction_goes_to_first_leave_no_rate() {
    let reactant = [
        0.0,
        -0.043_128_158_027_301_56,
        -0.078_149_364_383_249_94,
        0.032_667_251_572_286_02,
        0.076_606_599_611_872_23,
        0.032_277_018_669_288_68,
        0.004_188_246_655_489_461,
    ];
    let product = [-0.003_848_285_726_782_342_5, -0.080_374_620_234_557_88];
    let config = open_product(
        "wells-before",
        &reactant,
        &product,
        -0.086_981_499_211_436_75,
    );
    let text = std::fs::read_to_string(&config).unwrap();
    let text = text.replace("[1000.0]", "[300.0]\ncoupling_factors = [1.0, 5000.0]");
    std::fs::write(&config, text).unwrap();
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(3));
    let report = report(&output);
    let [weak, strong] = [0, 1].map(|row| &report["results"][row]);
    for row in [weak, strong] {
        assert_eq!(row["status"], "refused", "{row}");
        assert!(row["rate_per_s"].is_null(), "{row}");
    }
    let reason = weak["refusal"]["reason"].as_str().unwrap();
    for part in [
        "[-1.553] bohr",
        "[0.626] bohr",
        "5.6 powers of ten",
        "golden-rule command",
    ] {
        assert!(reason.contains(part), "{part}: {reason}");
    }
    let reason = strong["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("[0.626] bohr"), "{reason}");
    assert!(!reason.contains("golden-rule command"), "{reason}");
}

/// Only one coordinate has an exact golden rule to put in place of the one of the paths.
#[test]
fn paths_that_merge_have_no_rate_with_two_coupled_coordinates() {
    let config = beside_barrier("merging-paths", 0.005, json!([[-2.0]]), 315.775);
    with_vibration(&config, 0.002);
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(3));
    let report = report(&output);
    let row = &report["results"][0];
    assert_eq!(row["status"], "refused");
    assert!(row["rate_per_s"].is_null() && row["log10_golden_rule"].is_null());
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("next to the barrier"), "{reason}");
}

/// The vibration cancels in the rate, so the row is that of one coordinate.
#[test]
fn a_vibration_that_is_the_same_in_both_states_changes_no_rate() {
    let config = beside_barrier("no-vibration", 0.005, json!([[-2.0]]), 315.775);
    let alone = report(&any_coupling(&config, &[]));
    let config = beside_barrier("side-vibration", 0.005, json!([[-2.0]]), 315.775);
    with_vibration(&config, 0.0);
    let both = report(&any_coupling(&config, &[]));
    assert_eq!(both["states"]["coordinates"], json!(["x", "y"]));
    let [alone, both] = [&alone, &both].map(|report| &report["results"][0]);
    assert_eq!(both["status"], alone["status"], "{both}");
    for key in ["log10_reduced_rate", "log10_error", "rate_per_s"] {
        let ratio = number(both, key) / number(alone, key);
        assert!((ratio - 1.0).abs() < 1e-9, "{key}: {both}");
    }
}

/// Three wells of which the file lists the highest, and a line that falls to an open product.
fn three_wells(name: &str) -> PathBuf {
    let reactant = [
        0.0,
        0.801_324_476_972_303_4,
        1.480_242_952_181_739_5,
        1.327_373_461_468_834,
        0.612_508_997_709_241_7,
        0.140_200_920_493_685_15,
        0.012_612_723_779_756_36,
    ];
    let product = [-0.217_906_687_406_311_7, -0.052_135_555_603_129_77];
    open_product(name, &reactant, &product, -1.042_910_929_810_175_5)
}

/// A reactant and a product in one coordinate by the coefficients of their powers. The file lists the
/// well at -3, and the coupling is 4e-7 hartree.
fn open_product(name: &str, reactant: &[f64], product: &[f64], crossing: f64) -> PathBuf {
    let energy = |coefficients: &[f64]| -> Vec<Value> {
        let terms = coefficients.iter().enumerate();
        terms
            .map(|(power, own)| json!({ "coefficient": own, "powers": { "x": power } }))
            .collect()
    };
    let file = json!({
        "coordinates": ["x"],
        "states": [
            { "name": "a", "energy_hartree": energy(reactant), "minima_bohr": [[-3.0]] },
            { "name": "b", "energy_hartree": energy(product) },
        ],
        "couplings": [{
            "between": ["a", "b"],
            "energy_hartree": [{ "coefficient": 4e-7 }],
            "crossings_bohr": [[crossing]],
        }],
    });
    let folder = folder(name);
    std::fs::write(folder.join("states.json"), file.to_string()).unwrap();
    let config = folder.join("config.toml");
    let text = format!(
        "temperatures = [1000.0]\n[system]\nname = \"{name}\"\n\
         [model]\nkind = \"diabatic\"\nmasses_amu = [2.014]\n\
         [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
         reactant = \"a\"\nproduct = \"b\"\n"
    );
    std::fs::write(&config, text).unwrap();
    config
}

/// The path from the listed well has 2.4 times the exact rate, which is from the levels of the
/// reactant on a grid and the continuum functions of the product.
#[test]
fn a_far_off_path_next_to_a_vibration_gives_way_to_the_exact_golden_rule() {
    let config = three_wells("three-wells-exact");
    with_vibration(&config, 0.0);
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    let row = &report["results"][0];
    assert_eq!(row["golden_rule_method"], "exact", "{row}");
    let distance = (number(row, "rate_per_s").ln() - 8.31843).abs();
    assert!(distance < 0.02, "{row}");
    assert!(
        distance / std::f64::consts::LN_10 < number(row, "log10_error"),
        "{row}"
    );
}

/// The well that the file does not list lies between the listed one and the crossing, so the listed
/// one has a path only with the vibration. The exact rate is from the levels of the reactant on a grid
/// and the continuum functions of the product.
#[test]
fn a_well_on_the_way_to_the_crossing_leaves_the_rate_of_the_golden_rule_row() {
    let reactant = [
        0.015_045_048_980_645_407,
        9.265_375_486_713_146e-5,
        -0.034_640_534_390_948_97,
        0.0,
        0.020_054_377_244_618_525,
    ];
    let product = [0.159_489_570_127_207_52, 0.104_202_705_754_965_8];
    let config = open_product(
        "well-on-the-way",
        &reactant,
        &product,
        -1.352_004_573_881_704_8,
    );
    let states = config.with_file_name("states.json");
    let file = std::fs::read_to_string(&states).unwrap();
    let file = file.replace("[[-3.0]]", "[[0.928666474206362]]");
    std::fs::write(&states, file).unwrap();

    let alone = report(&any_coupling(&config, &[]));
    assert_eq!(alone["results"][0]["status"], "refused", "{alone}");
    with_vibration(&config, 0.0);
    let both = report(&any_coupling(&config, &[]));
    let row = &both["results"][0];
    assert_eq!(row["status"], "approximate", "{row}");
    let distance = (number(row, "rate_per_s").ln() - 7.446_80).abs();
    assert!(
        distance / std::f64::consts::LN_10 < number(row, "log10_error"),
        "{row}"
    );
}

/// The golden rule of coupled coordinates has no exact rate, so what the command for it says about
/// the path counts here as well.
#[test]
fn a_far_off_path_with_coupled_coordinates_is_marked_as_the_golden_rule_marks_it() {
    let config = three_wells("three-wells-coupled");
    with_vibration(&config, 1e-3);
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    let row = &report["results"][0];
    assert_eq!(row["golden_rule_method"], "instanton", "{row}");
    assert_eq!(row["status"], "approximate", "{row}");
    assert!(number(row, "log10_error") > 2.3_f64.log10(), "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(!warning.contains("instanton equations alone"), "{warning}");
    let waves = &row["outgoing_waves"]["refusal"]["reason"];
    let reason = waves.as_str().unwrap_or_default();
    assert!(reason.contains("the reactant also has a minimum"), "{row}");
}

/// Two wells of which the file lists one, and a product that a barrier closes. The exact rate of the
/// states without the vibration is 1e-88 times that of the path. `mixed` is the term of the
/// vibration in `x y^2`, in the `states`.
fn closed_product(name: &str, mixed: f64, states: &[usize]) -> PathBuf {
    let reactant = [
        0.010_833_236_407_175_189,
        -5.761_467_266_436_633e-6,
        -0.032_657_560_506_266_14,
        0.0,
        0.024_622_798_153_279_84,
    ];
    let product = [
        -0.003_403_896_321_994_719,
        -0.049_662_765_543_574_38,
        -0.032_657_560_506_266_14,
        0.0,
        0.023_336_994_615_213_02,
        -0.004_484_691_738_547_705,
    ];
    let config = open_product(name, &reactant, &product, -0.286_709_458_091_585_6);
    with_vibration(&config, 0.0);
    let path = config.with_file_name("states.json");
    let mut file: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    file["states"][0]["minima_bohr"] = json!([[-0.814_300_395_445_843_8, 0.0]]);
    for state in states {
        let term = json!({ "coefficient": mixed, "powers": { "x": 1, "y": 2 } });
        let terms = file["states"][*state]["energy_hartree"].as_array_mut();
        terms.unwrap().push(term);
    }
    std::fs::write(&path, file.to_string()).unwrap();
    config
}

/// A small term of the vibration does not hide how far the rate is from the exact one.
#[test]
fn a_small_term_of_a_vibration_does_not_bring_back_a_refused_rate() {
    let config = closed_product("open-with-a-small-term", 1e-3, &[1]);
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(3));
    let row = report(&output)["results"][0].clone();
    assert_eq!(row["status"], "refused", "{row}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    let named = reason.contains("times the exact one of the states without y. The terms of y");
    assert!(named, "{reason}");
}

/// The barrier leaves the golden rule with the missing well without an error. The rate stays then,
/// as it does in `golden-rule`.
#[test]
fn a_missing_well_without_a_known_error_leaves_the_rate_without_one() {
    let config = closed_product("closed-with-a-missing-well", 0.03, &[0, 1]);
    let output = any_coupling(&config, &[]);
    let row = report(&output)["results"][0].clone();
    assert_eq!(row["status"], "approximate", "{row}");
    assert!(number(&row, "rate_per_s") > 0.0, "{row}");
    assert!(row["log10_error"].is_null(), "{row}");
    let warning = row["warning"].as_str().unwrap();
    for part in [
        "closes the product",
        "which `minima_bohr` does not have",
        "the `golden-rule` row with this well, which says how much the well changes the rate, has \
         no error",
    ] {
        assert!(warning.contains(part), "{part}: {warning}");
    }
}

/// Both coordinates are coupled in the product, and its valley bends away from the straight line
/// through the crossing. The barrier in it closes the product. The exact golden rule, from the flux
/// of outgoing waves in both coordinates, is 7.81e-19 per second, and that of the levels is 1.9e-7.
#[test]
fn a_barrier_beside_the_straight_line_leaves_the_rate_of_the_outgoing_waves() {
    let term = |coefficient: f64, x: i32, y: i32| json!({ "coefficient": coefficient, "powers": { "x": x, "y": y } });
    let reactant = json!([
        term(0.146_575_690_662_462_04, 2, 0),
        term(0.060_198_110_025_074_1, 4, 0),
        term(0.041_768_188_264_038_254, 0, 2),
    ]);
    let product = json!([
        term(0.174_444_684_822_997_6, 0, 0),
        term(-0.481_307_110_654_834_67, 1, 0),
        term(0.499_526_837_292_040_84, 2, 0),
        term(-0.150_101_167_045_596_42, 3, 0),
        term(0.041_768_188_264_038_254, 0, 2),
        term(-0.017_963_142_414_740_552, 1, 1),
        term(0.016_057_194_387_177_863, 0, 1),
        term(0.009_346_063_654_413_884, 2, 2),
    ]);
    let states = json!({
        "coordinates": ["x", "y"],
        "states": [
            { "name": "a", "energy_hartree": reactant, "minima_bohr": [[0.0, 0.0]] },
            { "name": "b", "energy_hartree": product },
        ],
        "couplings": [{
            "between": ["a", "b"],
            "energy_hartree": [{ "coefficient": 1e-5 }],
            "crossings_bohr": [[0.498_170_008_041_437_46, 0.0]],
        }],
    });
    let folder = folder("bent-behind-a-barrier");
    std::fs::write(folder.join("states.json"), states.to_string()).unwrap();
    let config = folder.join("config.toml");
    let text = "temperatures = [300.0]\n[system]\nname = \"bent\"\n\
                [model]\nkind = \"diabatic\"\nmasses_amu = [2.695470924706985, 4.761909250648848]\n\
                [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
                reactant = \"a\"\nproduct = \"b\"\n";
    std::fs::write(&config, text).unwrap();
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let row = report(&output)["results"][0].clone();
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["rate_method"], "outgoing-waves", "{row}");
    let away = (number(&row, "rate_per_s") / 7.81e-19).log10().abs();
    let rounded = 0.0006;
    assert!(away < number(&row, "log10_error") + rounded, "{row}");
}

/// Three coupled coordinates. The rate to all orders in the coupling is that of a separate program: the
/// levels of the reactant that decay into the waves of the product and are coupled through them.
#[test]
fn three_coordinates_have_the_rate_of_the_outgoing_waves() {
    let term = |coefficient: f64, x: i32, y: i32, z: i32| json!({ "coefficient": coefficient, "powers": { "x": x, "y": y, "z": z } });
    let reactant = json!([
        term(0.352_846_582_356_695_9, 2, 0, 0),
        term(0.118_464_028_736_635_32, 4, 0, 0),
        term(0.175_398_698_124_294_48, 0, 2, 0),
        term(-0.124_651_390_843_205_27, 1, 1, 0),
        term(0.072_465_108_842_781_1, 0, 0, 2),
        term(0.036_464_272_428_876_87, 1, 0, 1),
        term(0.000_434_589_404_480_143_7, 0, 1, 1),
    ]);
    let product = json!([
        term(0.028_808_122_134_918_183, 0, 0, 0),
        term(-0.031_392_460_568_720_11, 1, 0, 0),
        term(0.022_737_569_761_145_66, 2, 0, 0),
        term(-0.004_757_721_840_902_268, 3, 0, 0),
        term(0.175_398_698_124_294_48, 0, 2, 0),
        term(-0.072_010_157_566_922_21, 1, 1, 0),
        term(-0.030_262_651_763_166_646, 0, 1, 0),
        term(0.070_262_852_123_608_32, 2, 2, 0),
        term(0.072_465_108_842_781_1, 0, 0, 2),
        term(-0.074_717_919_312_410_27, 1, 0, 1),
        term(-0.022_879_575_685_871_89, 0, 0, 1),
        term(0.048_263_807_163_415_225, 2, 0, 2),
    ]);
    let states = json!({
        "coordinates": ["x", "y", "z"],
        "states": [
            { "name": "a", "energy_hartree": reactant, "minima_bohr": [[0.0, 0.0, 0.0]] },
            { "name": "b", "energy_hartree": product },
        ],
        "couplings": [{
            "between": ["a", "b"],
            "energy_hartree": [{ "coefficient": 3.454_006_252_871_296_3e-4 }],
            "crossings_bohr": [[0.248_977_788_148_550_84, 0.0, 0.0]],
        }],
    });
    let folder = folder("three-coordinates-waves");
    std::fs::write(folder.join("states.json"), states.to_string()).unwrap();
    let config = folder.join("config.toml");
    let text = "temperatures = [300.0]\n[system]\nname = \"three\"\n\
                [model]\nkind = \"diabatic\"\n\
                masses_amu = [4.500947052426637, 4.076112235777935, 1.164107840591322]\n\
                [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
                reactant = \"a\"\nproduct = \"b\"\n";
    std::fs::write(&config, text).unwrap();
    let row = report(&any_coupling(&config, &[]))["results"][0].clone();
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["rate_method"], "golden-rule", "{row}");
    assert_eq!(row["golden_rule_method"], "outgoing-waves", "{row}");
    assert!(
        (1e-4..0.1).contains(&number(&row, "next_order_in_coupling")),
        "{row}"
    );
    let away = (number(&row, "rate_per_s") / 1.472_89e8).log10().abs();
    assert!(away < 0.003 && away < number(&row, "log10_error"), "{row}");
}

/// A well with the quartic terms `x4` and `y4` that crosses `product` at 0.5 bohr on `x`, where the
/// product is `[slope, curvature]` along `x`. `mixed` is its term in `x y^2`.
fn well_and_product(
    name: &str,
    [x4, y4]: [f64; 2],
    [slope, curvature]: [f64; 2],
    mixed: f64,
    temperature: f64,
) -> PathBuf {
    let crossing = 0.025 + x4 / 16.0;
    let file = json!({
        "coordinates": ["x", "y"],
        "states": [
            { "name": "a", "minima_bohr": [[0.0, 0.0]], "energy_hartree": [
                { "coefficient": 0.1, "powers": { "x": 2 } },
                { "coefficient": 0.05, "powers": { "y": 2 } },
                { "coefficient": x4, "powers": { "x": 4 } },
                { "coefficient": y4, "powers": { "y": 4 } },
            ] },
            { "name": "b", "energy_hartree": [
                { "coefficient": crossing - 0.5 * slope - 0.25 * curvature },
                { "coefficient": slope, "powers": { "x": 1 } },
                { "coefficient": curvature, "powers": { "x": 2 } },
                { "coefficient": 0.05, "powers": { "y": 2 } },
                { "coefficient": mixed, "powers": { "x": 1, "y": 2 } },
            ] },
        ],
        "couplings": [{
            "between": ["a", "b"],
            "energy_hartree": [{ "coefficient": 1e-6 }],
            "crossings_bohr": [[0.5, 0.0]],
        }],
    });
    let folder = folder(name);
    std::fs::write(folder.join("states.json"), file.to_string()).unwrap();
    let config = folder.join("config.toml");
    let text = format!(
        "temperatures = [{temperature}]\n[system]\nname = \"{name}\"\n\
         [model]\nkind = \"diabatic\"\nmasses_amu = [1.0071927, 1.0071927]\n\
         [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
         reactant = \"a\"\nproduct = \"b\"\n"
    );
    std::fs::write(&config, text).unwrap();
    config
}

/// A cold path that rests in the product, whose lowest point on the line lies above the reactant. This
/// is all that `golden-rule` has against the rate. `quartic` are terms of the reactant.
fn resting_path(name: &str, quartic: [f64; 2]) -> PathBuf {
    well_and_product(name, quartic, [-0.375, 0.234], 0.01, 200.0)
}

fn first_row(output: &Output) -> Value {
    report(output)["results"][0].clone()
}

fn golden_rule_row(config: &Path) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(config)
        .output()
        .expect("run spectral-instanton");
    first_row(&output)
}

/// Nothing says how far the golden-rule rate is from the exact one.
#[test]
fn a_path_that_rests_in_the_product_has_a_rate_without_an_error() {
    let config = resting_path("rests-in-the-product", [0.0, 0.0]);
    let row = first_row(&any_coupling(&config, &[]));
    assert!(row["log10_error"].is_null(), "{row}");
    assert!(row["errors"]["golden_rule"].is_null(), "{row}");
    assert!(number(&row["errors"], "reactant") > 0.0, "{row}");

    let golden = golden_rule_row(&config);
    assert!(golden["ln_rate_error"].is_null(), "{golden}");
    for row in [row, golden] {
        assert_eq!(row["status"], "approximate", "{row}");
        assert!(number(&row, "rate_per_s") > 0.0, "{row}");
        let warning = row["warning"].as_str().unwrap();
        assert!(warning.contains("the product turns up again"), "{warning}");
        assert!(warning.contains("6.4 times too low"), "{warning}");
        assert!(!warning.contains("instanton equations alone"), "{warning}");
    }
}

/// The error of the reactant alone is 0.42 and then 0.53, and 0.5 is the largest one of a rate.
#[test]
fn a_resting_path_without_an_error_is_refused_for_a_part_that_is_known() {
    let row = |name: &str, y4: f64| {
        let config = resting_path(name, [0.1, y4]);
        first_row(&any_coupling(&config, &[]))
    };
    let kept = row("rests-with-a-rate", 0.1);
    assert_eq!(kept["status"], "approximate", "{kept}");
    assert!(number(&kept, "rate_per_s") > 0.0, "{kept}");
    assert!(kept["log10_error"].is_null(), "{kept}");
    let lost = row("rests-without-a-rate", 0.14);
    assert_eq!(lost["status"], "refused", "{lost}");
}

/// The distance of the instanton from the levels is in the error once. Both commands have their rate
/// from the outgoing waves otherwise.
#[test]
fn the_golden_rule_of_two_coupled_coordinates_is_the_rate_from_the_levels() {
    let config = well_and_product("levels", [0.05, 0.0], [-0.15, 0.0], 0.03, 300.0);
    let text = std::fs::read_to_string(&config).unwrap();
    let text = text.replace("[model.states]", "outgoing_waves = false\n[model.states]");
    std::fs::write(&config, text).unwrap();
    let golden = golden_rule_row(&config);
    assert_eq!(golden["status"], "ok", "{golden}");
    let row = first_row(&any_coupling(&config, &[]));
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["golden_rule_method"], "levels", "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("outgoing_waves is off"), "{warning}");
    let ratio = number(&row, "rate_per_s") / number(&golden, "rate_per_s");
    assert!((ratio - 1.0).abs() < 1e-5, "{ratio}");

    let instanton = number(&golden["coupled_levels"], "ln_instanton_rate");
    let away = (number(&golden, "ln_rate") - instanton).abs();
    assert!(away > 0.02, "{golden}");
    let error = number(&row["errors"], "golden_rule") * std::f64::consts::LN_10;
    assert!((error - away - 0.1).abs() < 1e-4, "{error} {away}");
}

/// Two coupled coordinates whose product is open behind a well of its own.
struct OpenBehindWell {
    masses: [f64; 2],
    /// Coefficients of `x^2`, `x^4`, `y^2` and `x y`.
    reactant: [f64; 4],
    /// Coefficients of `1`, `x`, `x^2`, `x^3`, `y^2`, `x y`, `y` and `x^2 y^2`.
    product: [f64; 8],
    coupling: f64,
    crossing: f64,
}

const LEVELS_FAR_APART: OpenBehindWell = OpenBehindWell {
    masses: [1.6479279326962102, 1.256714429749466],
    reactant: [
        0.15251047848158839,
        0.04591190920220796,
        0.03207077129149465,
        -0.012596665597279682,
    ],
    product: [
        0.07941783165718129,
        -0.33517537128637137,
        0.36161392987554375,
        -0.10441749774593988,
        0.03207077129149465,
        0.04807291324057391,
        0.0037003938044171086,
        0.0040315983879896065,
    ],
    coupling: 1e-05,
    crossing: 0.27752168931448334,
};

const UNDER_A_BARRIER: OpenBehindWell = OpenBehindWell {
    masses: [5.5268555245672095, 6.557296850100211],
    reactant: [
        0.48033897468453585,
        0.0803174103742373,
        0.12158065951869909,
        0.18193882427539054,
    ],
    product: [
        0.06029423633763223,
        -0.17581275012109931,
        0.19363120800285494,
        -0.056851099363563126,
        0.12158065951869909,
        -0.04226302847780402,
        -0.015908746991940257,
        0.010724545457867654,
    ],
    coupling: 4.1441111989737896e-05,
    crossing: 0.2416218917467128,
};

const LEVELS_THAT_MEET: OpenBehindWell = OpenBehindWell {
    masses: [7.7608257508894, 5.927544441049653],
    reactant: [
        0.6809575773932823,
        0.25142573923204015,
        0.07693768504406927,
        0.10695264070006394,
    ],
    product: [
        0.03353873363761341,
        -0.14096080208594922,
        0.10030200978014789,
        -0.01829746886526705,
        0.07693768504406927,
        0.016465651518013935,
        -0.004118199666638753,
        0.020984804063738732,
    ],
    coupling: 0.00017143102556474576,
    crossing: 0.14729908997641633,
};

const STRONG_COUPLING: OpenBehindWell = OpenBehindWell {
    masses: [12.461819839964482, 2.25391437626286],
    reactant: [
        0.6273165995684026,
        0.09846202398168162,
        0.046340241072019936,
        0.04850727458521595,
    ],
    product: [
        0.033437608056265146,
        -0.1168027032238049,
        0.06603059778382743,
        -0.010027676783708408,
        0.046340241072019936,
        -0.02247465720696275,
        -0.018706489204018722,
        0.0077930791630043275,
    ],
    coupling: 0.0022663891856984464,
    crossing: 0.16091755459717072,
};

const LEVEL_BETWEEN_OTHERS: OpenBehindWell = OpenBehindWell {
    masses: [4.433784541059452, 1.3438054607483596],
    reactant: [
        0.26517954610951217,
        0.016626852035100576,
        0.030133576357796735,
        0.06422019115849191,
    ],
    product: [
        0.03562692969205773,
        -0.10576154097569389,
        0.05093073823756754,
        -0.00651024655065059,
        0.030133576357796735,
        0.01096923933877821,
        -0.00535371349317062,
        0.0029655892322726766,
    ],
    coupling: 0.005344944193372401,
    crossing: 0.22923429290967592,
};

impl OpenBehindWell {
    fn rows(&self, name: &str, temperature: f64, factors: &[f64]) -> Vec<Value> {
        let terms = |coefficients: &[f64], powers: &[[i32; 2]]| -> Vec<Value> {
            let own = coefficients.iter().zip(powers);
            own.map(|(own, [x, y])| {
                let mut powers = json!({ "x": x, "y": y });
                let kept = powers.as_object_mut().unwrap();
                kept.retain(|_, power| *power != 0);
                json!({ "coefficient": own, "powers": powers })
            })
            .collect()
        };
        let reactant = terms(&self.reactant, &[[2, 0], [4, 0], [0, 2], [1, 1]]);
        let powers = [
            [0, 0],
            [1, 0],
            [2, 0],
            [3, 0],
            [0, 2],
            [1, 1],
            [0, 1],
            [2, 2],
        ];
        let file = json!({
            "coordinates": ["x", "y"],
            "states": [
                { "name": "a", "minima_bohr": [[0.0, 0.0]], "energy_hartree": reactant },
                { "name": "b", "energy_hartree": terms(&self.product, &powers) },
            ],
            "couplings": [{
                "between": ["a", "b"],
                "energy_hartree": [{ "coefficient": self.coupling }],
                "crossings_bohr": [[self.crossing, 0.0]],
            }],
        });
        let folder = folder(name);
        std::fs::write(folder.join("states.json"), file.to_string()).unwrap();
        let config = folder.join("config.toml");
        let masses = self.masses;
        let text = format!(
            "temperatures = [{temperature}]\ncoupling_factors = {factors:?}\n\
             [system]\nname = \"{name}\"\n\
             [model]\nkind = \"diabatic\"\nmasses_amu = {masses:?}\n\
             [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
             reactant = \"a\"\nproduct = \"b\"\n"
        );
        std::fs::write(&config, text).unwrap();
        let report = report(&any_coupling(&config, &[]));
        report["results"].as_array().unwrap().clone()
    }
}

/// `ln` of the rate over the exact one per second, and the error of the row.
fn away_from(row: &Value, exact: f64) -> [f64; 2] {
    let error = number(row, "log10_error") * std::f64::consts::LN_10;
    [(number(row, "rate_per_s") / exact).ln(), error]
}

fn assert_has(row: &Value, exact: f64) {
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["rate_method"], "outgoing-waves", "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("closed well"), "{warning}");
    let [away, error] = away_from(row, exact);
    assert!(away.abs() < error && error < 0.1, "{away} {row}");
}

/// The exact rates of the next tests are those of a separate program: the decaying states of both
/// surfaces on a grid in the coordinates of the file, with the first one turned into the complex plane
/// behind the way out. The rate of the first pass is 15 times too high here.
#[test]
fn what_comes_back_is_in_the_rate_at_every_coupling() {
    let rows = LEVELS_FAR_APART.rows("waves-weak", 200.0, &[1.0, 100.0, 200.0]);
    for (row, ln_exact) in rows.iter().zip([14.1993_f64, 23.4118, 24.7999]) {
        assert_has(row, ln_exact.exp());
    }
    assert!(number(&rows[2], "adiabatic_weight") > 0.01, "{}", rows[2]);
}

#[test]
fn a_strong_coupling_has_the_rate_to_all_orders() {
    let rows = STRONG_COUPLING.rows("waves-strong", 300.0, &[1.0, 4.0]);
    for (row, ln_exact) in rows.iter().zip([23.372_f64, 26.183]) {
        assert_has(row, ln_exact.exp());
    }
    assert!(number(&rows[1], "adiabatic_weight") > 0.5, "{}", rows[1]);
    // Some levels empty within a vibration.
    let waves = &rows[1]["outgoing_waves"];
    assert!(number(waves, "ln_sum_over_once") > 0.01, "{waves}");
}

/// The coupling lowers the golden rule by 0.17 %, which is more than the error.
#[test]
fn a_weak_coupling_has_more_than_the_golden_rule() {
    let row = &UNDER_A_BARRIER.rows("waves-next-order", 200.0, &[1.0])[0];
    let [golden, exact] = [2.995_370_266e-8, 2.990_300_346e-8];
    assert_has(row, exact);
    let [away, error] = away_from(row, golden);
    assert!(away.abs() > error, "{away} {row}");
}

/// A level of the reactant lies on a narrow one of the product, and the coupling is stronger than the
/// decay of that level. The golden rule is more than 1.5 times too high.
#[test]
fn levels_that_meet_have_a_rate() {
    let row = &LEVELS_THAT_MEET.rows("waves-meet", 300.0, &[1.0])[0];
    assert!(number(row, "adiabatic_weight") < 1e-3, "{row}");
    assert_has(row, 13.126);
}

/// The coupling moves a level of the reactant down by more than `k_B T` between levels of the product,
/// and a search that stays near the levels without the coupling misses it. The rate without it is seven
/// times too low. A higher level is split into several ones, which is the error of this row.
#[test]
fn a_level_that_the_coupling_moves_far_is_found() {
    let row = &LEVEL_BETWEEN_OTHERS.rows("waves-moved", 200.0, &[1.0])[0];
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["rate_method"], "outgoing-waves", "{row}");
    let [away, error] = away_from(row, 18.398_f64.exp());
    assert!(away.abs() < error, "{away} {row}");
}

#[test]
fn a_configuration_that_cannot_be_used_exits_two_and_says_why() {
    for (name, changes, message) in [
        (
            "two-densities",
            (
                DRIVING_FORCE,
                "driving_force_kcal_mol = 0.0\ncutoff_cm1 = 500.0",
            ),
            "either cutoff_cm1, or oscillator_cm1",
        ),
        (
            "endless-oscillator",
            ("oscillator_cm1 = 834.04176", "oscillator_cm1 = 1e300"),
            "model.oscillator_cm1 is 1e300",
        ),
        (
            "too-cold",
            ("temperatures = [300.0]", "temperatures = [1e-3]"),
            "temperatures has 1e-3 K",
        ),
        (
            "zero-factor",
            (FACTORS, "coupling_factors = [0.0]"),
            "coupling_factors",
        ),
        (
            "zero-coupling",
            ("coupling_cm1 = 208.51044", "coupling_cm1 = 0.0"),
            "model.coupling_cm1",
        ),
        (
            "endless-coupling",
            ("coupling_cm1 = 208.51044", "coupling_cm1 = inf"),
            "model.coupling_cm1",
        ),
        (
            "no-temperature",
            ("temperatures = [300.0]", "temperatures = []"),
            "temperatures",
        ),
    ] {
        let output = any_coupling(&bath(name, &[changes]), &[]);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{name}: {errors}");
        assert!(output.stdout.is_empty(), "{name}");
        assert!(errors.contains(message), "{name}: {errors}");
    }
    let lines =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/config/golden-rule-lines.toml");
    let text = std::fs::read_to_string(lines).unwrap();
    let text = text.replace(
        "energies_kcal_mol = [-2.0, -5.0, -10.0]",
        "temperatures = [300.0]",
    );
    let path = folder("lines").join("config.toml");
    std::fs::write(&path, text).unwrap();
    let output = any_coupling(&path, &[]);
    assert_eq!(output.status.code(), Some(2));
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(
        errors.contains("spin-boson, diabatic and molecule"),
        "{errors}"
    );
}

#[test]
fn a_crossing_point_has_no_rate_at_any_coupling() {
    let config = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples/config/golden-rule-crossing-point.toml");
    let text = std::fs::read_to_string(config).unwrap();
    let start = text.find("energies_kcal_mol").unwrap();
    let end = text.find("temperatures").unwrap();
    let path = folder("crossing-point").join("config.toml");
    std::fs::write(&path, text.replace(&text[start..end], "")).unwrap();
    let output = any_coupling(&path, &[]);
    assert_eq!(output.status.code(), Some(2));
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(
        errors.contains("no rate for the model crossing-point"),
        "{errors}"
    );
}

/// Two atoms with quadratic surfaces along their bond, once as a molecule for `golden-rule` and
/// once as diabatic states of the bond alone for `any-coupling`. The product falls apart, so the
/// correlation function does not come back.
#[test]
fn a_weak_coupling_has_the_golden_rule_of_the_same_molecule() {
    let (masses, omega, temperature) = ([1.007_825_03_f64, 78.918_337_6], 0.009_f64, 600.0);
    let reduced = masses[0] * masses[1] / (masses[0] + masses[1]);
    let stiffness = reduced * 1_822.888_486_209 * omega * omega;
    let length = (omega / stiffness).sqrt();
    // The surfaces turn with the molecule. What is left of the turning in the path falls as one
    // over the length of the bond, 2e-4 at 270 bohr.
    let (rest, step) = (27_000.0, 3.5 * length);
    let height = 0.5 * stiffness * step * step;
    let (slope, curvature) = (-2.0 * omega / length, -0.3 * stiffness);
    let folder = folder("two-atoms");
    let write = |name: &str, text: String| std::fs::write(folder.join(name), text).unwrap();

    let point = |bond: f64, energy: f64, slope: f64, curvature: f64| {
        let mut hessian = vec![0.0; 36];
        for (axis, value) in [slope / bond, slope / bond, curvature].iter().enumerate() {
            for (i, j, sign) in [(0, 0, 1.0), (3, 3, 1.0), (0, 3, -1.0), (3, 0, -1.0)] {
                hessian[(i + axis) * 6 + j + axis] = sign * value;
            }
        }
        json!({
            "elements": ["H", "Br"],
            "coordinates_bohr": [0.0, 0.0, 0.0, 0.0, 0.0, bond],
            "energy_hartree": energy,
            "gradient_hartree_bohr": [0.0, 0.0, -slope, 0.0, 0.0, slope],
            "hessian_hartree_bohr2": hessian,
        })
        .to_string()
    };
    let bond = rest + step;
    write("minimum.json", point(rest, 0.0, 0.0, stiffness));
    write("a.json", point(bond, height, stiffness * step, stiffness));
    write("b.json", point(bond, height, slope, curvature));
    write(
        "molecule.toml",
        format!(
            "temperatures = [{temperature}]\n[system]\nname = \"two atoms\"\n\
             [model]\nkind = \"molecule\"\nmasses_amu = {masses:?}\ncoupling_cm1 = 1.0\n\
             [model.surfaces]\nkind = \"quadratic\"\nminimum = \"minimum.json\"\n\
             reactant = \"a.json\"\nproduct = \"b.json\"\n"
        ),
    );

    let constant = height - slope * step + 0.5 * curvature * step * step;
    let states = json!({
        "coordinates": ["x"],
        "states": [
            {
                "name": "a",
                "energy_hartree": [{"coefficient": 0.5 * stiffness, "powers": {"x": 2}}],
                "minima_bohr": [[0.0]],
            },
            {
                "name": "b",
                "energy_hartree": [
                    {"coefficient": constant},
                    {"coefficient": slope - curvature * step, "powers": {"x": 1}},
                    {"coefficient": 0.5 * curvature, "powers": {"x": 2}},
                ],
                "minima_bohr": [],
            },
        ],
        "couplings": [{
            "between": ["a", "b"],
            "energy_hartree": [{"coefficient": 4.556_335_252_9e-6}],
            "crossings_bohr": [[step]],
        }],
    });
    write("states.json", states.to_string());
    write(
        "states.toml",
        format!(
            "temperatures = [{temperature}]\ncoupling_factors = [1.0]\n\
             [system]\nname = \"one bond\"\n\
             [model]\nkind = \"diabatic\"\nmasses_amu = [{reduced}]\n\
             [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
             reactant = \"a\"\nproduct = \"b\"\n"
        ),
    );

    let golden = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(folder.join("molecule.toml"))
        .output()
        .expect("run spectral-instanton");
    let golden = &report(&golden)["results"][0];
    let joined = &report(&any_coupling(&folder.join("states.toml"), &[]))["results"][0];
    assert_eq!(joined["golden_rule_method"], "time-integral", "{joined}");
    let ratio = number(golden, "harmonic_ratio_to_exact");
    assert!((ratio - 0.9867).abs() < 1e-4, "{golden}");
    // The molecule also turns, with a larger moment of inertia at the crossing.
    let turning = (bond / rest).powi(2);
    let exact = number(golden, "rate_per_s") / ratio / turning;
    let distance = number(joined, "rate_per_s") / exact - 1.0;
    assert!(distance.abs() < 1e-5, "{distance}: {golden} {joined}");
}
