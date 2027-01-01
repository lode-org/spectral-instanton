//! `kind = "potlibc"` against a stand-in for the potlibc library.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// The stand-in for potlibc 0.2.2 and for a later version.
fn libraries() -> &'static [PathBuf; 2] {
    static BUILT: OnceLock<[PathBuf; 2]> = OnceLock::new();
    BUILT.get_or_init(|| {
        let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("potlibc-stand-in");
        std::fs::create_dir_all(&directory).expect("create the directory of the stand-in");
        for name in ["barrier", "stops", "water", "h3plusuno", "ripples"] {
            std::fs::write(directory.join(format!("libpotlibc-{name}.so")), "").expect("plugin");
        }
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/potlibc_stand_in.c");
        [("old", None), ("new", Some("-DLATER_VERSION"))].map(|(name, option)| {
            let library = directory.join(format!("{name}.so"));
            let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
                .args(["-shared", "-fPIC", "-O1", "-o"])
                .arg(&library)
                .args(option)
                .arg(&source)
                .arg("-lm")
                .status()
                .expect("run the C compiler");
            assert!(built.success());
            library
        })
    })
}

struct Case<'a> {
    library: &'a Path,
    surface: &'a str,
    /// Empty for one atom without `system.geometry`.
    atoms: &'a str,
    keys: &'a str,
    options: &'a str,
}

fn scan(case: &Case) -> Output {
    static CASES: AtomicUsize = AtomicUsize::new(0);
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "potlibc-case-{}",
        CASES.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&directory).expect("create the directory of the case");
    let atoms: Vec<&str> = case.atoms.split(' ').collect();
    let rows: String = atoms
        .iter()
        .enumerate()
        .map(|(index, symbol)| format!("{symbol} {index}.0 0.0 0.0\n"))
        .collect();
    std::fs::write(
        directory.join("saddle.xyz"),
        format!("{}\n\n{rows}", atoms.len()),
    )
    .expect("write geometry");
    let masses = vec!["1.0"; atoms.len()].join(", ");
    let geometry = match case.atoms {
        "" => "",
        _ => "geometry = \"saddle.xyz\"",
    };
    let config = directory.join("config.toml");
    std::fs::write(
        &config,
        format!(
            r#"
                {}
                temperatures = [290.0, 150.0]
                [system]
                name = "stand-in"
                {geometry}
                masses_amu = [{masses}]
                [pes]
                kind = "potlibc"
                surface = "{}"
                library = "{}"
                {}
            "#,
            case.options,
            case.surface,
            case.library.display(),
            case.keys
        ),
    )
    .expect("write config");
    command(&config)
}

fn command(config: &Path) -> Output {
    run("scan", config)
}

fn run(command: &str, config: &Path) -> Output {
    let plugins = libraries()[0].parent().expect("directory of the stand-in");
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg(command)
        .arg(config)
        .env("POTLIBC_PLUGIN_DIR", plugins)
        .output()
        .expect("run spectral-instanton")
}

fn rows(output: &Output) -> Vec<serde_json::Value> {
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)));
    report["results"].as_array().expect("rows").clone()
}

fn barrier(surface: &str) -> Output {
    barrier_with(surface, "")
}

fn barrier_with(surface: &str, options: &str) -> Output {
    scan(&Case {
        library: &libraries()[0],
        surface,
        atoms: "H",
        keys: "",
        options,
    })
}

/// The message of a configuration that is refused before any row.
fn refusal(library: &Path, surface: &str, atoms: &str, keys: &str) -> String {
    let output = scan(&Case {
        library,
        surface,
        atoms,
        keys,
        options: "",
    });
    assert_eq!(output.status.code(), Some(2), "{surface} {atoms} {keys}");
    assert!(output.stdout.is_empty());
    String::from_utf8(output.stderr).expect("UTF-8")
}

#[test]
fn a_named_surface_gives_the_rate_of_its_barrier() {
    let eckart = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("potlibc-eckart.toml");
    std::fs::write(
        &eckart,
        r#"
            temperatures = [290.0, 150.0]
            [system]
            name = "the same barrier in one dimension"
            [pes]
            kind = "eckart"
            opacity = 12.0
            crossover_temperature = 300.0
        "#,
    )
    .expect("write config");
    let expected = rows(&command(&eckart));
    let found = rows(&barrier("barrier"));
    assert_eq!(found.len(), 2);
    for (found, expected) in found.iter().zip(&expected) {
        assert_eq!(found["status"], "ok", "{found}");
        let bar = found["stopping_bar"]["total"].as_f64().expect("bar")
            + expected["stopping_bar"]["total"].as_f64().expect("bar");
        let difference = found["ln_kappa"].as_f64().expect("rate")
            - expected["ln_kappa"].as_f64().expect("rate");
        assert!(difference.abs() <= bar, "{difference:e} beside {bar:e}");
    }
}

#[test]
fn every_option_of_the_rate_takes_a_named_surface() {
    let direct = rows(&barrier("barrier"));
    let interpolated = "determinant = \"interpolated\"\nstrictness = \"production\"";
    for (found, direct) in rows(&barrier_with("barrier", interpolated))
        .iter()
        .zip(&direct)
    {
        assert_eq!(found["status"], "ok", "{found}");
        assert!(found["evaluations"]["interpolation_nodes"].is_number());
        assert!(found["bend"].is_null(), "the default is off: {found}");
        let rate = |row: &serde_json::Value| row["ln_kappa"].as_f64().expect("rate");
        assert!((rate(found) - rate(direct)).abs() < 1e-5);
    }
    // The search of the uniform route stops at 150 K on this surface.
    let uniform = "route = \"uniform\"\nstrictness = \"production\"";
    let found = &rows(&barrier_with("barrier", uniform))[0];
    assert_eq!(found["status"], "uncertain", "{found}");
    assert!(found["bend"].is_null(), "the default is off: {found}");
    let bar = found["stopping_bar"]["total"].as_f64().expect("bar")
        + direct[0]["stopping_bar"]["total"].as_f64().expect("bar");
    let difference =
        found["ln_kappa"].as_f64().expect("rate") - direct[0]["ln_kappa"].as_f64().expect("rate");
    assert!(difference.abs() <= bar, "{difference:e} beside {bar:e}");
    // One atom has no bend. The option is taken and the row says why.
    for row in rows(&barrier_with("barrier", "bend_integral = true")) {
        assert_eq!(row["status"], "ok", "{row}");
        let reason = row["bend"]["refusal"].as_str().expect("reason");
        assert!(reason.contains("free nonlinear molecule"), "{reason}");
    }
}

/// `[pes]` of a named surface has no key for the products or for the forces. The digits of
/// the machine decide the noise here, so one row can have a rate where its neighbour is
/// refused, for the noise or for what it hides.
#[test]
fn noise_in_the_products_names_no_setting_that_a_surface_does_not_have() {
    let temperatures: Vec<String> = [290.0, 150.0]
        .iter()
        .flat_map(|kelvin| (0..4).map(move |step| (kelvin - 1e-6 * f64::from(step)).to_string()))
        .collect();
    let at = |surface: &str| {
        let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("potlibc-noisier");
        std::fs::create_dir_all(&directory).expect("create the directory of the case");
        std::fs::write(directory.join("saddle.xyz"), "1\n\nH 0.0 0.0 0.0\n").expect("geometry");
        let config = directory.join(format!("{surface}.toml"));
        std::fs::write(
            &config,
            format!(
                r#"
                    temperatures = [{}]
                    [system]
                    name = "stand-in"
                    geometry = "saddle.xyz"
                    masses_amu = [1.0]
                    [pes]
                    kind = "potlibc"
                    surface = "{surface}"
                    library = "{}"
                "#,
                temperatures.join(", "),
                libraries()[0].display()
            ),
        )
        .expect("write config");
        rows(&command(&config))
    };
    let (exact, noisier) = (at("barrier"), at("noisier"));
    assert_eq!((exact.len(), noisier.len()), (8, 8));
    let mut of_noise = 0;
    for (exact, row) in exact.iter().zip(&noisier) {
        let reasons: Vec<&str> = ["refusal", "plain_refusal"]
            .iter()
            .filter_map(|field| row[field]["reason"].as_str())
            .collect();
        for reason in &reasons {
            of_noise += usize::from(reason.contains("product_noise"));
            for setting in ["hvp_step_bohr", "self-consistent", "engine"] {
                assert!(!reason.contains(setting), "{reason}");
            }
        }
        let rate = &row["recommended"];
        let Some(value) = rate["ln_kappa"].as_f64() else {
            assert_eq!(row["status"], "refused", "{row}");
            assert!(!reasons.is_empty(), "{row}");
            continue;
        };
        assert!(
            row["status"] == "ok" || row["status"] == "uncertain",
            "{row}"
        );
        let bar = rate["bar"].as_f64().expect("a bar");
        let right = exact["recommended"]["ln_kappa"].as_f64().expect("a rate");
        assert!((value - right).abs() <= bar, "{value} {right} {bar:e}");
    }
    assert!(of_noise > 0, "no row names the noise of the products");
}

#[test]
fn less_noise_in_the_products_is_in_the_bar_of_the_rate() {
    let (exact, noisy) = (rows(&barrier("barrier")), rows(&barrier("noisy")));
    assert_eq!(noisy.len(), 2);
    for (exact, row) in exact.iter().zip(&noisy) {
        let [value, right] = [row, exact].map(|row| row["ln_kappa"].as_f64().expect("a rate"));
        let [bar, clean] =
            [row, exact].map(|row| row["stopping_bar"]["total"].as_f64().expect("a bar"));
        assert!((value - right).abs() <= bar, "{value} {right} {bar:e}");
        assert!(bar > 100.0 * clean, "{bar:e} {clean:e}");
        assert_eq!(row["stopping_bar"]["target_met"], false);
    }
}

/// The Hessians on the points of an orbit do not settle on this surface.
#[test]
fn the_direct_determinant_follows_an_interpolated_one_that_gives_no_rate() {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("potlibc-ripples");
    std::fs::create_dir_all(&directory).expect("create the directory of the case");
    std::fs::write(directory.join("saddle.xyz"), "1\n\nH 0.0 0.0 0.0\n").expect("write geometry");
    let row = |determinant: &str| {
        let config = directory.join(format!("{determinant}.toml"));
        std::fs::write(
            &config,
            format!(
                r#"
                    temperatures = [220.0]
                    determinant = "{determinant}"
                    [system]
                    name = "a mode across that ripples"
                    geometry = "saddle.xyz"
                    masses_amu = [1.0]
                    [pes]
                    kind = "potlibc"
                    surface = "ripples"
                    library = "{}"
                "#,
                libraries()[0].display()
            ),
        )
        .expect("write config");
        rows(&command(&config))[0].clone()
    };
    let (direct, found) = (row("direct"), row("interpolated"));
    assert!(found["ln_kappa"].is_number(), "{found}");
    assert_eq!(found["ln_kappa"], direct["ln_kappa"]);
    assert!(direct["evaluations"].get("determinant_fallback").is_none());
    let reason = (found["evaluations"]["determinant_fallback"].as_str()).expect("reason");
    let warning = found["warning"].as_str().expect("warning");
    assert!(warning.contains(reason), "{warning}");
    assert!(
        warning.contains("taken directly from the surface"),
        "{warning}"
    );
}

/// The integral has the first word on an orbit with a second negative mode.
/// Where it gives no rate, the search for an orbit of index one follows.
#[test]
fn an_integral_that_gives_no_rate_does_not_end_the_search() {
    let plain = rows(&barrier_with("softens", ""));
    let asked = rows(&barrier_with("softens", "bend_integral = true"));
    assert!(plain[1]["evaluations"]["orbit_fallback"].is_string());
    for (asked, plain) in asked.iter().zip(&plain) {
        assert_eq!(asked["formula"], "gaussian", "{asked}");
        assert_eq!(asked["ln_kappa"], plain["ln_kappa"]);
        assert!(asked["bend"]["refusal"].is_string());
    }
}

/// The rate of one soft direction, with keys at the top and at the end of the input.
fn stiff_saddle(name: &str, options: &str, tables: &str) -> Output {
    let options = format!("temperatures = [150.0]\n{options}");
    soft_saddle("stiff-saddle", name, &options, tables)
}

fn soft_saddle(surface: &str, name: &str, options: &str, tables: &str) -> Output {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("potlibc-{surface}"));
    std::fs::create_dir_all(&directory).expect("create the directory of the case");
    let atoms = if surface == "walled-beside-two" { 2 } else { 1 };
    let geometry = format!("{atoms}\n\n{}", "H 0.0 0.0 0.0\n".repeat(atoms));
    std::fs::write(directory.join("saddle.xyz"), geometry).expect("geometry");
    let masses = vec![1.0; atoms];
    let config = directory.join(format!("{name}.toml"));
    std::fs::write(
        &config,
        format!(
            r#"
                {options}
                [system]
                name = "one soft direction"
                geometry = "saddle.xyz"
                masses_amu = {masses:?}
                [pes]
                kind = "potlibc"
                surface = "{surface}"
                library = "{}"
                {tables}
            "#,
            libraries()[0].display()
        ),
    )
    .expect("write config");
    run("rate", &config)
}

/// The exact rate is the flux over every state of the two directions on a grid.
/// The barrier alone, without a soft direction, has a rate that is 0.13 too low.
#[test]
fn a_soft_direction_is_integrated_where_its_motion_is_not_harmonic() {
    const EXACT: f64 = 12.359;
    let of = |row: &serde_json::Value, path: &str| row.pointer(path).and_then(|v| v.as_f64());
    let left_out = |bar: f64| {
        let off = rows(&stiff_saddle("off", "direction_integral = false", ""));
        assert_eq!(off[0]["status"], "uncertain", "{}", off[0]);
        let warning = off[0]["warning"].as_str().expect("warning");
        assert!(warning.contains("direction_integral = false"), "{warning}");
        assert!(off[0]["soft_direction"]["shift"].is_null());
        let rate = of(&off[0], "/ln_kappa").expect("rate");
        assert!(rate - EXACT > 0.9 && rate - EXACT > bar, "{rate}");
        rate
    };
    for (uniform, name) in [(false, "alone"), (true, "beside")] {
        let row = &rows(&stiff_saddle(name, &format!("uniform = {uniform}"), ""))[0];
        assert_eq!(row["status"], "ok", "{row}");
        assert_eq!(row["recommended"]["formula"], "direction-integrated");
        let own = &row["soft_direction"];
        assert_eq!(own["integrated"], true);
        let ratio = of(own, "/ratio").expect("ratio");
        assert!((ratio - 0.11).abs() < 0.01, "{ratio}");
        let rate = of(row, "/recommended/ln_kappa").expect("rate");
        let bar = of(row, "/recommended/bar").expect("bar");
        assert!((rate - EXACT).abs() < 0.17, "{rate}");
        assert!((rate - EXACT).abs() < bar && bar < 0.7, "{bar}");
        // The plain rate stays, and the uniform one has the push of its own.
        let plain = of(row, "/ln_kappa").expect("rate");
        assert_eq!(plain, left_out(bar));
        assert!((rate - plain - of(own, "/shift").expect("shift")).abs() < 1e-3);
        assert_eq!(own.get("back_action").is_some(), !uniform, "{own}");
        let calls = of(own, "/evaluations/hvps").expect("calls");
        assert!(calls > 0.0 && of(row, "/total_evaluations/hvps").expect("calls") > calls);
        assert!(row["stopping_bar"].get("soft_direction").is_none());
    }
}

/// The potential that is only for the bar leads down beyond the last place here. The exact rate is
/// the flux over every state on a grid.
#[test]
fn a_potential_of_the_bar_that_leads_down_does_not_widen_it() {
    const EXACT: f64 = 6.4118;
    for uniform in [false, true] {
        let options = format!("temperatures = [216.0973645051547]\nuniform = {uniform}");
        let name = format!("down-{uniform}");
        let row = rows(&soft_saddle("bonded-saddle", &name, &options, "")).remove(0);
        assert_eq!(row["status"], "ok", "{row}");
        assert_eq!(row["soft_direction"]["integrated"], true, "{row}");
        let [rate, bar] = ["ln_kappa", "bar"].map(|name| row["recommended"][name].as_f64());
        let (rate, bar) = (rate.expect("a rate"), bar.expect("a bar"));
        assert!((rate - EXACT).abs() < bar && bar < 0.7, "{rate} {bar}");
    }
}

/// The energy moves beside the path, and the forces do not. The rate moves with it.
#[test]
fn a_step_of_the_energy_along_a_soft_direction_is_in_the_bar_or_refuses_the_integral() {
    for uniform in [false, true] {
        let row = |surface: &str| {
            let options = format!("temperatures = [150.0]\nuniform = {uniform}");
            rows(&soft_saddle(
                surface,
                &format!("step-{uniform}"),
                &options,
                "",
            ))
            .remove(0)
        };
        let best = |row: &serde_json::Value| {
            ["ln_kappa", "bar"].map(|name| row["recommended"][name].as_f64().expect("a rate"))
        };
        let (smooth, stepped) = (row("stiff-saddle"), row("stepped-saddle"));
        for row in [&smooth, &stepped] {
            assert_eq!(row["status"], "ok", "{row}");
            assert_eq!(row["soft_direction"]["integrated"], true, "{row}");
        }
        let energies = |row: &serde_json::Value| row["soft_direction"]["energies"].as_f64();
        assert!(energies(&smooth).expect("a part") < 0.01, "{smooth}");
        let part = energies(&stepped).expect("a part");
        let ([rate, bar], [moved, wider]) = (best(&smooth), best(&stepped));
        let moved = (moved - rate).abs();
        assert!(moved > 0.05 && part > 0.9 * moved, "{moved} {part}");
        assert!(wider - bar > 0.9 * part, "{bar} {wider} {part}");

        let dropped = row("dropped-saddle");
        assert_eq!(dropped["status"], "uncertain", "{dropped}");
        assert_eq!(dropped["soft_direction"]["integrated"], false);
        let warning = dropped["warning"].as_str().expect("a warning");
        for part in ["do not fit its gradients", "another electronic state"] {
            assert!(warning.contains(part), "{warning}");
        }
        assert!(!warning.contains("ridge"), "{warning}");
    }
}

/// Where rates of one saddle at several temperatures contradict each other. They fall
/// where a colder one is below a warmer one by more than both bars. They jump where one
/// lies further than its bar from the polynomial in `1/T` through the nearest one on
/// either side and up to two more.
fn contradictions(rates: &[[f64; 3]]) -> Vec<String> {
    let mut rates = rates.to_vec();
    rates.sort_by(|a, b| b[0].total_cmp(&a[0]));
    let mut found = Vec::new();
    for (i, &[at, rate, bar]) in rates.iter().enumerate() {
        for [colder, lower, other] in &rates[i + 1..] {
            if rate - lower > bar + other {
                found.push(format!("{at} K falls to {colder} K"));
            }
        }
        if i == 0 || i + 1 == rates.len() {
            continue;
        }
        let away = |k: &usize| (1.0 / rates[*k][0] - 1.0 / at).abs();
        let mut more: Vec<usize> = (0..rates.len()).filter(|k| k.abs_diff(i) > 1).collect();
        more.sort_by(|a, b| away(a).total_cmp(&away(b)));
        let near = [i - 1, i + 1].into_iter().chain(more.into_iter().take(2));
        let near: Vec<[f64; 2]> = near.map(|k| [1.0 / rates[k][0], rates[k][1]]).collect();
        let curve = near.iter().enumerate().map(|(k, [x, value])| {
            let others = near.iter().enumerate().filter(|(other, _)| *other != k);
            value
                * others
                    .map(|(_, [y, _])| (1.0 / at - y) / (x - y))
                    .product::<f64>()
        });
        if (curve.sum::<f64>() - rate).abs() > bar {
            found.push(format!("{at} K jumps"));
        }
    }
    found
}

#[test]
fn integrated_rates_of_one_saddle_do_not_contradict_each_other() {
    let options = "temperatures = [190.0, 170.0, 150.0, 130.0]";
    let rows = rows(&soft_saddle("stiff-saddle", "several", options, ""));
    let of = |row: &serde_json::Value, path: &str| row.pointer(path).unwrap().as_f64().unwrap();
    let mut rates: Vec<[f64; 3]> = (rows.iter())
        .map(|row| {
            assert_eq!(row["status"], "ok", "{row}");
            assert_eq!(row["soft_direction"]["integrated"], true, "{row}");
            [
                "/temperature_k",
                "/recommended/ln_kappa",
                "/recommended/bar",
            ]
            .map(|path| of(row, path))
        })
        .collect();
    assert_eq!(contradictions(&rates), Vec::<String>::new());
    rates[1][1] += 4.0;
    assert!(contradictions(&rates).len() > 1);
}

/// A hole of the surface beside the path. A step from one place to the next can pass over
/// it, and the integral then has a potential between them that is not there.
#[test]
fn a_second_valley_beside_the_orbit_is_not_passed_over() {
    let options = "temperatures = [190.0, 170.0, 150.0, 130.0]";
    for row in rows(&soft_saddle("second-valley", "several", options, "")) {
        assert_eq!(row["status"], "uncertain", "{row}");
        let bar = row["recommended"]["bar"].as_f64().expect("bar");
        assert!(bar > 0.0, "{row}");
    }
}

#[test]
fn the_text_names_the_integral_over_a_direction_and_no_noise_as_the_reason_of_a_missed_target() {
    let config = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("potlibc-stiff-saddle/text.toml");
    assert!(stiff_saddle("text", "", "").status.success());
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .args(["rate", "--format", "text"])
        .arg(&config)
        .output()
        .expect("run");
    let text = String::from_utf8(output.stdout).expect("text");
    assert!(
        text.contains("the target does not limit the error of the integral"),
        "{text}"
    );
    assert!(!text.contains("noisy"), "{text}");
}

/// The orbit leaves the line between 301.5 and 302 K. There the ring that starts from
/// it is unstable against the direction, and the plain rate has a pole.
#[test]
fn a_direction_that_the_ring_is_unstable_against_is_not_passed_over() {
    let options = "temperatures = [303.0, 301.8, 301.3]\nuniform = false";
    let rows = rows(&soft_saddle("softens", "split", options, ""));
    let ratio = |row: &serde_json::Value| row["soft_direction"]["ratio"].as_f64().expect("ratio");
    for row in [&rows[0], &rows[2]] {
        assert_eq!(row["status"], "ok", "{row}");
        assert_eq!(row["soft_direction"]["integrated"], true, "{row}");
        assert!(ratio(row) > 0.0 && ratio(row) < 0.05, "{row}");
        let shift = row["soft_direction"]["shift"].as_f64().expect("shift");
        assert!(shift < -2.0, "{shift}");
    }
    let row = &rows[1];
    assert_eq!(row["status"], "uncertain", "{row}");
    assert!(ratio(row) < 0.0, "{row}");
    let warning = row["warning"].as_str().expect("warning");
    assert!(warning.contains("not above zero"), "{warning}");
    assert!(warning.contains("unstable against it"), "{warning}");
}

/// A direction as stiff on the orbit as at the saddle, with a wall of y^4. The exact rate
/// is the sum over its levels times the flux over the barrier.
#[test]
fn a_direction_that_is_not_soft_is_integrated_too_where_it_ends_at_a_wall() {
    const EXACT: f64 = 1.9597;
    let of = |surface: &str, name: &str, option: &str| {
        let options = format!("temperatures = [233.17044168058587]\n{option}");
        rows(&soft_saddle(surface, name, &options, "")).remove(0)
    };
    let number = |row: &serde_json::Value, path: &str| {
        let value = row.pointer(path).and_then(|value| value.as_f64());
        value.unwrap_or_else(|| panic!("no {path} in {row}"))
    };
    let shift = number(&of("walled", "shift", ""), "/soft_direction/shift");
    for (surface, option, formula) in [
        ("walled", "", "uniform-direction-integrated"),
        ("walled", "uniform = false", "direction-integrated"),
        ("walled-beside-soft", "", "uniform-direction-integrated"),
        ("walled-beside-softer", "", "uniform-direction-integrated"),
        (
            "walled-beside-softer",
            "uniform = false",
            "direction-integrated",
        ),
        ("walled-beside-two", "", "uniform-direction-integrated"),
        ("walled-creased", "", "uniform-direction-integrated"),
    ] {
        let row = of(surface, formula, option);
        assert_eq!(row["status"], "ok", "{row}");
        assert_eq!(row["recommended"]["formula"], formula);
        let own = &row["soft_direction"];
        assert!((number(own, "/ratio") - 1.0).abs() < 1e-6, "{own}");
        assert!((number(own, "/shift") - shift).abs() < 1e-6, "{own}");
        let beside = surface.starts_with("walled-beside-");
        assert_eq!(own["integrates_second"], beside, "{own}");
        assert_eq!(
            (&own["turns"], &own["other_turns"]),
            (&false.into(), &false.into())
        );
        assert_eq!(own["other_shift"].is_null(), !beside, "{own}");
        let creased = surface == "walled-creased";
        assert_eq!(row["ln_kappa"].is_null(), creased, "{row}");
        if !creased {
            let off = (number(&row, "/recommended/ln_kappa") - EXACT).abs();
            assert!(off < 0.2 && off < number(&row, "/recommended/bar"), "{row}");
        }
    }
    let left_out = of("walled", "off", "direction_integral = false");
    assert_eq!(left_out["status"], "uncertain", "{left_out}");
    let off = number(&left_out, "/recommended/ln_kappa") - EXACT;
    assert!(off > 0.9 && off > number(&left_out, "/recommended/bar"));
}

/// The mode along z gives way away from the saddle, where the derivatives there say little
/// about it. It is apart from the others, so the exact rate has the sum over its levels as a
/// factor. Where nothing holds it there is no exact rate.
#[test]
fn a_uniform_rate_has_the_size_of_another_vibration_from_its_levels() {
    const FACTOR: f64 = 0.6798;
    const EXACT: f64 = 1.9597 + FACTOR;
    let of = |surface: &str| {
        let options = "temperatures = [233.17044168058587]";
        rows(&soft_saddle(surface, "uniform", options, "")).remove(0)
    };
    let held = of("walled-beside-loose");
    let number = |path: &str| {
        let value = held.pointer(path).and_then(|value| value.as_f64());
        value.unwrap_or_else(|| panic!("no {path} in {held}"))
    };
    let formula = "uniform-direction-integrated";
    assert_eq!(held["recommended"]["formula"], formula, "{held}");
    let size = number("/soft_direction/other_vibrations");
    assert!((size - FACTOR).abs() < 0.02, "{size}");
    let off = (number("/recommended/ln_kappa") - EXACT).abs();
    assert!(off < number("/recommended/bar"), "{held}");

    let falling = of("walled-beside-falling");
    assert_eq!(falling["recommended"]["formula"], formula, "{falling}");
    assert_eq!(falling["status"], "uncertain", "{falling}");
    assert!(falling["soft_direction"]["other_vibrations"].is_null());
    let warning = falling["warning"].as_str().expect("a warning");
    assert!(warning.contains("it is not held within"), "{warning}");
}

/// A distance along a straight line ends where the atom has gone a quarter of the way round.
/// The exact rate is the sum over the levels of the rotation times the flux over the barrier.
#[test]
fn a_direction_that_turns_like_a_rotation_is_not_integrated_and_is_in_the_bar() {
    const EXACT: f64 = 2.8305;
    let row = rows(&soft_saddle(
        "rotor",
        "rate",
        "temperatures = [233.17044168058587]",
        "",
    ))
    .remove(0);
    assert_eq!(row["status"], "uncertain", "{row}");
    let own = &row["soft_direction"];
    assert_eq!(own["integrated"], false, "{own}");
    let why = own["refusal"].as_str().expect("a refusal");
    assert!(why.contains("internal rotation"), "{why}");
    assert_eq!(
        (&own["turns"], &own["other_turns"]),
        (&true.into(), &false.into())
    );
    // The change is that of the levels, -0.32, or larger.
    let shift = own["shift"].as_f64().expect("a size");
    assert!(shift.abs() > 0.32 && shift.abs() < 3.0, "{own}");
    let best = &row["recommended"];
    let off = (best["ln_kappa"].as_f64().expect("a rate") - EXACT).abs();
    assert!(
        off < 0.6 && off < best["bar"].as_f64().expect("a bar"),
        "{row}"
    );
}

/// The plain rate is refused below the crossover temperature of 300 K, and above it
/// there is no orbit. The direction is too soft for the places here.
#[test]
fn a_uniform_rate_alone_is_uncertain_where_a_direction_is_not_measured() {
    for (name, option, why) in [
        ("on", "", "takes too many calls"),
        (
            "off",
            "direction_integral = false",
            "direction_integral = false",
        ),
    ] {
        let options = format!("temperatures = [200.0, 330.0]\n{option}");
        let rows = rows(&soft_saddle("creased-saddle", name, &options, ""));
        for (row, status) in rows.iter().zip(["uncertain", "ok"]) {
            assert_eq!(row["status"], status, "{row}");
            assert_eq!(row["recommended"]["formula"], "uniform");
            assert!(row["ln_kappa"].is_null());
        }
        let own = &rows[0]["soft_direction"];
        let ratio = own["ratio"].as_f64().expect("ratio");
        assert!(ratio > 0.0 && ratio < 0.3, "{ratio}");
        assert_eq!(own["integrated"], false);
        let warning = rows[0]["warning"].as_str().expect("warning");
        assert!(warning.contains(why), "{warning}");
        assert!(rows[1]["soft_direction"].is_null());
    }
}

const FIRST_ORDER: &str = r#"
    [[anharmonic.reactants]]
    name = "atom"
    atoms = [0]
    geometry = "saddle.xyz"
"#;

#[test]
fn the_integral_over_a_direction_is_refused_beside_the_first_order_of_it() {
    let output = stiff_saddle("both", "direction_integral = true", FIRST_ORDER);
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("cannot be combined"), "{error}");
}

/// The rows of the molecule with a turn, in the order of `temperatures`.
fn turn(name: &str, temperatures: &str, options: &str) -> Vec<serde_json::Value> {
    turn_on("turn", "scan", name, temperatures, options)
}

fn turn_on(
    surface: &str,
    command: &str,
    name: &str,
    temperatures: &str,
    options: &str,
) -> Vec<serde_json::Value> {
    let rotation = "[internal_rotation]\naxis = [1, 2]\nrotor = [3]\nframe = [0]";
    molecule_with_a_turn(surface, command, name, temperatures, options, rotation)
}

fn molecule_with_a_turn(
    surface: &str,
    command: &str,
    name: &str,
    temperatures: &str,
    options: &str,
    rotation: &str,
) -> Vec<serde_json::Value> {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("potlibc-{name}"));
    std::fs::create_dir_all(&directory).expect("create the directory of the case");
    let bohr = 0.529177210903;
    let atoms = [
        ("H", 1.9, 0.0),
        ("C", 0.0, 0.0),
        ("O", 0.0, 4.0),
        ("H", -1.8, 4.0),
    ]
    .map(|(symbol, x, z)| format!("{symbol} {:.14} 0.0 {:.14}\n", x * bohr, z * bohr));
    std::fs::write(
        directory.join("saddle.xyz"),
        format!("4\n\n{}", atoms.concat()),
    )
    .expect("write geometry");
    let config = directory.join("config.toml");
    std::fs::write(
        &config,
        format!(
            r#"
                temperatures = [{temperatures}]
                strictness = "production"
                {options}
                [system]
                name = "a turn"
                geometry = "saddle.xyz"
                masses_amu = [1.0, 12.0, 16.0, 1.0]
                molecule = true
                {rotation}
                [pes]
                kind = "potlibc"
                surface = "{surface}"
                library = "{}"
            "#,
            libraries()[0].display()
        ),
    )
    .expect("write config");
    rows(&run(command, &config))
}

/// The force jumps just past the turning points of the orbits. What that does to the
/// rate is in the bar of the integral once, over the orbit from the saddle and over
/// the turned one. The recommended bar has the error of the orbit once as well, where
/// the integral and the uniform rate both start from it.
///
/// The part of the uniform bar for the soft modes is nearly all for the turn here. The
/// uniform rate has the turn harmonic. The integral has its potential, and the path
/// relaxed at each angle, so that part is no error of it. What is left is that of the
/// other soft modes, which are harmonic in both.
#[test]
fn a_jump_of_the_force_is_in_the_bar_of_a_rotation_once() {
    let number = |value: &serde_json::Value| value.as_f64().unwrap_or(0.0);
    let rows = turn_on("creased-turn", "rate", "crease", "140.0, 90.0", "");
    for (row, orbit) in rows.iter().zip(["saddle", "half-period"]) {
        let (turn, bar) = (&row["internal_rotation"], &row["stopping_bar"]);
        assert_eq!(turn["gaussian"]["orbit"], orbit, "{row}");
        let integrated = &turn["integrated"]["bar"];
        let jump = number(&bar["force_jump"]);
        assert!(jump > 1e-3, "{bar}");
        let left = number(&integrated["gaussian"]) - jump - number(&bar["products"]);
        assert!(
            left > 0.0 && left < 5e-4,
            "{orbit}: {left:e} beside {jump:e}"
        );
        // The line to the turned orbit crosses the crease as well, so its integral keeps a
        // small rest. The way of the integral around has it too, so it counts there.
        let rest = number(&turn["gaussian"]["bar"]) - number(&integrated["gaussian"]);
        if orbit == "saddle" {
            assert_eq!(rest, 0.0);
        } else {
            let energies = number(&integrated["energies"]);
            assert!(rest > 1e-4, "{rest:e}");
            assert!((rest - energies).abs() < 0.02 * rest, "{energies:e}");
        }
        let sum: f64 = (integrated.as_object().expect("a bar").iter())
            .filter(|(name, _)| *name != "total")
            .map(|(_, part)| number(part))
            .sum();
        assert!((number(&integrated["total"]) - sum).abs() < 1e-12);
    }
    let turned = &rows[1];
    assert_eq!(turned["formula"], "rotation-integrated");
    let integrated = &turned["internal_rotation"]["integrated"]["bar"]["total"];
    assert_eq!(turned["stopping_bar"]["total"], *integrated);

    let row = &rows[0];
    assert_eq!(row["formula"], "gaussian");
    assert_eq!(row["recommended"]["formula"], "rotation-integrated");
    let uniform = &row["uniform"]["bar"];
    let gap = number(&row["uniform"]["ln_kappa"]) - number(&row["ln_kappa"]);
    let (every, others) = (
        number(&uniform["soft_modes"]),
        number(&row["internal_rotation"]["other_soft_modes"]),
    );
    assert!(others > 0.0 && others < 0.1 * every, "{others} of {every}");
    let once = number(&row["internal_rotation"]["integrated"]["bar"]["total"])
        + number(&uniform["total"])
        - number(&uniform["numerical"])
        - (every - others)
        + gap.abs();
    let bar = number(&row["recommended"]["bar"]);
    assert!((bar - once).abs() < 1e-6, "{bar} and {once}");
}

/// The straight line from the saddle to an orbit turned by half a period takes the turning
/// atom through the axis. The energy is compared on a line around it.
#[test]
fn a_step_of_the_energy_on_the_way_to_a_turned_orbit_is_in_the_bar() {
    let number = |value: &serde_json::Value| value.as_f64().expect("number");
    let [smooth, stepped] = ["turn", "stepped-turn"].map(|surface| {
        turn_on(
            surface,
            "scan",
            &format!("step-{surface}"),
            "90.0, 60.0",
            "",
        )
    });
    for (smooth, stepped) in smooth.iter().zip(&stepped) {
        for row in [smooth, stepped] {
            let gaussian = &row["internal_rotation"]["gaussian"];
            assert_eq!(gaussian["orbit"], "half-period", "{row}");
        }
        let moved = (number(&stepped["ln_kappa"]) - number(&smooth["ln_kappa"])).abs();
        let bar = |row: &serde_json::Value| number(&row["stopping_bar"]["total"]);
        assert!(moved > 0.2 && bar(smooth) < 0.02, "{moved} {smooth}");
        assert!(moved <= bar(stepped), "{moved} {stepped}");
    }
}

/// The same without a word about the rotation, where the plain rate is recommended. Its bar
/// has what the turn and the other vibrations do to each other as well, which is larger. No
/// force and no Hessian has the step, so that part is the same in both rows. The size of the
/// softest direction comes from energies, so the step widens that part of the bar too. What
/// the second bar has more beside it is the part for the step alone.
#[test]
fn a_step_of_the_energy_is_in_the_bar_of_a_turned_orbit_without_a_declared_rotation() {
    let number = |value: &serde_json::Value| value.as_f64().expect("number");
    let [smooth, stepped] = ["turn", "stepped-turn"].map(|surface| {
        let name = format!("undeclared-{surface}");
        molecule_with_a_turn(surface, "rate", &name, "60.0", "", "")[0].clone()
    });
    for row in [&smooth, &stepped] {
        assert_eq!(row["formula"], "gaussian", "{row}");
        assert_eq!(row["recommended"]["formula"], "plain", "{row}");
    }
    assert_eq!(smooth["status"], stepped["status"], "{stepped}");
    let more = |of: &dyn Fn(&serde_json::Value) -> f64| of(&stepped) - of(&smooth);
    let coupling = more(&|row| number(&row["path_coupling"]["bar"]));
    assert!(coupling.abs() < 1e-3, "{coupling}");

    let direction = more(&|row| number(&row["soft_direction"]["bar"]));
    assert!(direction >= 0.0, "{direction}");

    let moved = more(&|row| number(&row["ln_kappa"])).abs();
    let of_energies =
        |row: &serde_json::Value| row["stopping_bar"]["energies"].as_f64().unwrap_or(0.0);
    assert!(moved > 0.4 && of_energies(&smooth) < 1e-3, "{smooth}");
    let recommended = more(&|row| number(&row["recommended"]["ln_kappa"])).abs();
    for (moved, part) in [
        (moved, more(&of_energies)),
        (
            recommended,
            more(&|row| number(&row["recommended"]["bar"])) - direction,
        ),
    ] {
        assert!((moved..1.2 * moved).contains(&part), "{moved} and {part}");
    }
}

/// The integral starts from the orbit of each route, on the chirped one also
/// where that orbit is unstable against the turn and has no rate.
#[test]
fn every_route_integrates_over_a_rotation() {
    let number = |value: &serde_json::Value| value.as_f64().expect("number");
    let temperatures = "140.0, 90.0";
    let expected = turn("chirped", temperatures, "");
    assert_eq!(expected[0]["formula"], "gaussian");
    assert_eq!(expected[1]["formula"], "rotation-integrated");
    for (name, options) in [
        ("interpolated", "determinant = \"interpolated\""),
        ("uniform", "route = \"uniform\""),
    ] {
        let found = turn(name, temperatures, options);
        let integrated = if name == "uniform" { 1 } else { 2 };
        for (row, expected) in found.iter().zip(&expected).take(integrated) {
            let (turn, expected) = (&row["internal_rotation"], &expected["internal_rotation"]);
            let (rate, expected) = (&turn["integrated"], &expected["integrated"]);
            let bar = number(&rate["bar"]["total"]) + number(&expected["bar"]["total"]);
            let difference = number(&rate["ln_kappa"]) - number(&expected["ln_kappa"]);
            assert!(
                difference.abs() <= bar,
                "{name}: {difference:e} beside {bar:e}"
            );
        }
        assert_eq!(found[0]["formula"], "gaussian", "{name}");
        assert_eq!(found[0]["internal_rotation"]["saddle_orbit_morse_index"], 1);
        if integrated == 2 {
            assert_eq!(found[1]["formula"], "rotation-integrated", "{name}");
            assert_eq!(found[1]["internal_rotation"]["saddle_orbit_morse_index"], 2);
        } else {
            let reason = found[1]["refusal"]["reason"].as_str().expect("reason");
            assert!(reason.contains("use route = \"chirped\""), "{reason}");
        }
    }
}

#[test]
fn a_surface_that_ends_its_process_or_gives_no_number_refuses_the_row() {
    for (surface, reason) in [
        ("stops", "(exit status 0)"),
        ("crashes", "(signal 6)"),
        ("not-finite", "non-finite result"),
    ] {
        // The path at 290 K does not reach the faulty geometries. The larger orbits
        // that measure the error of its rate do.
        let found = rows(&barrier(surface));
        assert_eq!(found[0]["status"], "uncertain", "{surface}");
        assert!(found[0]["ln_kappa"].is_number(), "{surface}");
        assert_eq!(found[1]["status"], "refused", "{surface}");
        assert!(found[1]["ln_kappa"].is_null());
        let found = found[1]["refusal"]["reason"].as_str().expect("reason");
        assert!(found.contains(reason), "{surface}: {found}");
    }
}

/// Atoms (symbol, mass in u, place in Angstrom) in a cube of 30 Angstrom.
fn in_a_cell(name: &str, surface: &str, atoms: &[(&str, f64, [f64; 3])], system: &str) -> Output {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("potlibc-{name}"));
    std::fs::create_dir_all(&directory).expect("create the directory of the case");
    let counts = vec!["1"; atoms.len()].join(" ");
    let masses: Vec<_> = atoms.iter().map(|atom| atom.1.to_string()).collect();
    let mut con = format!(
        "cell\n{{\"con_spec_version\":2}}\n30.0 30.0 30.0\n90.0 90.0 90.0\n0 0\n0 0 0\n{}\n{counts}\n{}\n",
        atoms.len(),
        masses.join(" ")
    );
    for (index, (symbol, _, [x, y, z])) in atoms.iter().enumerate() {
        con += &format!(
            "{symbol}\nCoordinates of Component {}\n{x:.14} {y:.14} {z:.14} 0 {index}\n",
            index + 1
        );
    }
    std::fs::write(directory.join("saddle.con"), con).expect("write geometry");
    let config = directory.join("config.toml");
    std::fs::write(
        &config,
        format!(
            r#"
                temperatures = [290.0]
                [system]
                name = "{name}"
                geometry = "saddle.con"
                {system}
                [pes]
                kind = "potlibc"
                surface = "{surface}"
                library = "{}"
            "#,
            libraries()[0].display()
        ),
    )
    .expect("write config");
    command(&config)
}

#[test]
fn a_periodic_key_that_contradicts_the_surface_is_refused() {
    let bohr = 0.529177210903;
    let held = [("H", 1.0, [0.0; 3])];
    let free = [
        ("H", 1.0, [1.9 * bohr, 0.0, 0.0]),
        ("C", 12.0, [0.0; 3]),
        ("O", 16.0, [0.0, 0.0, 4.0 * bohr]),
        ("H", 1.0, [-1.8 * bohr, 0.0, 4.0 * bohr]),
    ];
    for (name, surface, atoms, system, reason) in [
        (
            "held-as-periodic",
            "barrier",
            &held[..],
            "periodic = true",
            "something holds the system in place; set system.periodic = false",
        ),
        (
            "free-as-held",
            "turn",
            &free[..],
            "periodic = false",
            "nothing holds the system in place; set system.periodic = true",
        ),
        (
            "molecule-as-periodic",
            "turn",
            &free[..],
            "periodic = true",
            "the surface does not repeat the atoms",
        ),
    ] {
        let output = in_a_cell(name, surface, atoms, system);
        let message = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{name}: {message}");
        assert!(output.stdout.is_empty(), "{name}");
        assert!(message.contains(reason), "{name}: {message}");
    }
    let row = &rows(&in_a_cell("held", "barrier", &held, "periodic = false"))[0];
    assert_eq!(row["status"], "ok", "{row}");
}

#[test]
fn a_surface_that_returns_zero_is_refused() {
    let library = &libraries()[0];
    let zero = refusal(library, "zero", "H", "");
    assert!(zero.contains("returns zero for the force"), "{zero}");
    let constant = refusal(library, "no-energy", "H", "");
    assert!(
        constant.contains("gives the energy 0 hartree"),
        "{constant}"
    );
}

#[test]
fn a_surface_that_nothing_holds_must_be_a_molecule() {
    let free = refusal(&libraries()[0], "free-pair", "H H", "");
    assert!(free.contains("system.molecule = true"), "{free}");
}

#[test]
fn atoms_order_and_charge_must_be_those_of_the_surface() {
    for library in libraries() {
        let order = refusal(library, "water", "H O H", "");
        assert!(order.contains("the atoms O H H in this order"), "{order}");
        let atoms = refusal(library, "water", "O H", "");
        assert!(atoms.contains("has other atoms"), "{atoms}");
        let sized = refusal(library, "any-size", "Al Cu", "");
        assert!(sized.contains("for the atoms Al Al"), "{sized}");
    }
    let [_, new] = libraries();
    let charge = refusal(new, "water", "O H H", "charge = -1");
    assert!(charge.contains("of charge 0"), "{charge}");
    let ion = refusal(new, "h3plusuno", "H H H", "charge = 0");
    assert!(ion.contains("of charge 1"), "{ion}");
}

#[test]
fn the_report_gives_the_charge_or_why_it_is_not_known() {
    let [old, new] = libraries();
    let run = |library, surface, keys, options| {
        let output = scan(&Case {
            library,
            surface,
            atoms: "H",
            keys,
            options,
        });
        assert_eq!(output.status.code(), Some(0), "{surface} {keys}");
        String::from_utf8(output.stdout).expect("UTF-8")
    };
    let unpublished = "this version of potlibc does not publish the charge of `barrier`";
    let unknown = "potlibc does not know the charge of `no-charge`: the deposit states none";
    let unchecked = format!("{unknown}; pes.charge was not checked");
    for (library, surface, keys, value, note) in [
        (new, "barrier", "", Some(0), None),
        (old, "barrier", "", None, Some(unpublished)),
        (new, "no-charge", "", None, Some(unknown)),
        (
            new,
            "no-charge",
            "charge = -1",
            Some(-1),
            Some(unchecked.as_str()),
        ),
    ] {
        let report: serde_json::Value =
            serde_json::from_str(&run(library, surface, keys, "")).expect("JSON");
        let expected = serde_json::json!({ "value": value, "note": note });
        assert_eq!(report["charge"], expected);
    }
    let csv = run(new, "no-charge", "[output]\nformat = \"csv\"", "");
    let mut lines = csv.lines();
    assert!(lines.next().expect("header").contains(
        ",charge,charge_note,bar_energies,force_noise,force_noise_allowed,uniform_bar_soft_modes,\
         reactant_level_bar_stiff_modes,"
    ));
    for line in lines {
        assert!(line.contains(&format!(",,{unknown},,,,")), "{line}");
    }
}

#[test]
fn a_published_geometry_is_taken_only_where_it_is_stationary() {
    let [old, new] = libraries();
    let run = |atoms| {
        let output = scan(&Case {
            library: new,
            surface: "barrier",
            atoms,
            keys: "",
            options: "",
        });
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON");
        report
    };
    let (published, given) = (run(""), run("H"));
    assert_eq!(
        published["geometry"],
        "potlibc for H: top of the barrier (b.f)"
    );
    for row in 0..2 {
        assert_eq!(published["results"][row]["status"], "ok");
        assert_eq!(
            published["results"][row]["ln_kappa"],
            given["results"][row]["ln_kappa"]
        );
    }
    for (library, surface, reason) in [
        (
            new,
            "stops",
            "test input (s.f), is not stationary on this surface",
        ),
        (new, "no-charge", "potlibc has no geometry for it"),
        (new, "any-size", "takes any number of atoms"),
        (old, "barrier", "does not say what its geometries are"),
    ] {
        let message = refusal(library, surface, "", "");
        assert!(message.contains(reason), "{message}");
        assert!(message.contains("needs system.geometry"), "{message}");
    }
}

/// The message of a command without `system.geometry` that is refused.
fn refusal_without_geometry(command: &str, surface: &str, system: &str, output: &str) -> String {
    let config = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("potlibc-{command}-{surface}.toml"));
    std::fs::write(
        &config,
        format!(
            r#"
                temperatures = [290.0]
                [system]
                name = "stand-in"
                {system}
                [pes]
                kind = "potlibc"
                surface = "{surface}"
                library = "{}"
                {output}
            "#,
            libraries()[1].display()
        ),
    )
    .expect("write config");
    let output = run(command, &config);
    let message = String::from_utf8(output.stderr).expect("UTF-8");
    assert_eq!(output.status.code(), Some(2), "{message}");
    message
}

#[test]
fn a_published_geometry_gets_the_checks_of_one_from_a_file() {
    let periodic = "masses_amu = [1.0]\nperiodic = true";
    let message = refusal_without_geometry("scan", "barrier", periodic, "");
    assert!(message.contains("repeats along no axis"), "{message}");
    let isotopes = "masses_amu = [1.0, 2.0]\nmolecule = true";
    let file = "[output]\norbit_file = \"orbit.con\"";
    let message = refusal_without_geometry("orbit", "free-pair", isotopes, file);
    assert!(message.contains("one mass per element symbol"), "{message}");
}

#[test]
fn a_pseudo_atom_is_refused_with_what_potlibc_says_about_it() {
    let [old, new] = libraries();
    let message = refusal(old, "methyl", "C H", "");
    assert!(
        message.contains("position 1: an atom without an element"),
        "{message}"
    );
    let message = refusal(new, "methyl", "C H", "");
    assert!(
        message.contains("position 1: the pseudo-atom C* (methyl group)"),
        "{message}"
    );
}

#[test]
fn an_unknown_name_lists_the_closest_ones() {
    let library = &libraries()[0];
    let message = refusal(library, "Watter", "O H H", "");
    assert!(message.contains("no surface `Watter`"), "{message}");
    assert!(
        message.contains("closest of its 5 names are water"),
        "{message}"
    );
    let library = refusal(Path::new("/no/libpotlibc.so"), "water", "O H H", "");
    assert!(library.contains("set the key `library`"), "{library}");
}

/// `golden-rule` with two states of a stand-in, both atoms at first a little off the minimum
/// and off the crossing. A third atom is in the same row.
fn golden_rule(library: &Path, surface: &str, atoms: &[&str], states: [usize; 2]) -> Output {
    golden_rule_with(library, surface, atoms, states, 24.0, "")
}

fn golden_rule_with(
    library: &Path,
    surface: &str,
    atoms: &[&str],
    states: [usize; 2],
    mass: f64,
    keys: &str,
) -> Output {
    static CASES: AtomicUsize = AtomicUsize::new(0);
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "potlibc-states-{}",
        CASES.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&directory).expect("create the directory of the case");
    let masses = vec![mass.to_string(); atoms.len()].join(", ");
    // Distance of the first two atoms, and how far the third is off their line.
    let starts = match surface {
        "almost-straight" => [(1.33, 0.15), (1.53, 0.0)],
        "lower-well" => [(1.24, 0.0), (1.9, 0.0)],
        _ => [(1.33, 0.0), (1.53, 0.0)],
    };
    for (file, (distance, off)) in ["minimum", "crossing"].iter().zip(starts) {
        let row = [(0.0, 0.0), (0.0, distance), (off, distance + 1.06)];
        let lines: String = (atoms.iter().zip(row))
            .map(|(atom, (x, z))| format!("{atom} {x} 0.0 {z}\n"))
            .collect();
        std::fs::write(
            directory.join(format!("{file}.xyz")),
            format!("{}\n\n{lines}", atoms.len()),
        )
        .expect("write geometry");
    }
    let config = directory.join("config.toml");
    std::fs::write(
        &config,
        format!(
            r#"
                temperatures = [600.0]
                [system]
                name = "stand-in"
                [model]
                kind = "diabatic"
                masses_amu = [{masses}]
                [model.states]
                kind = "potlibc"
                surface = "{surface}"
                library = "{}"
                reactant = {}
                product = {}
                minimum = "minimum.xyz"
                crossing = "crossing.xyz"
                {keys}
            "#,
            library.display(),
            states[0],
            states[1],
        ),
    )
    .expect("write config");
    run("golden-rule", &config)
}

/// The states depend on the distance of two atoms, and a file of polynomials has the same
/// states in one coordinate with the reduced mass. The rates differ by the rotation: the
/// moment of inertia grows from 2.5 bohr at the minimum to 2.93 bohr at the crossing.
#[test]
fn two_states_give_the_rate_of_the_same_states_in_one_coordinate() {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(
        directory.join("potlibc-states.json"),
        r#"{
            "coordinates": ["r"],
            "states": [
                {"name": "spring", "minima_bohr": [[0.0]],
                 "energy_hartree": [{"coefficient": 0.17, "powers": {"r": 2}}]},
                {"name": "line",
                 "energy_hartree": [{"coefficient": 0.0575},
                                    {"coefficient": -0.06, "powers": {"r": 1}}]}
            ],
            "couplings": [{"between": ["spring", "line"], "crossings_bohr": [[0.43]],
                "energy_hartree": [{"coefficient": 2e-4},
                                   {"coefficient": 2e-4, "powers": {"r": 1}}]}]
        }"#,
    )
    .expect("write states");
    let config = directory.join("potlibc-states.toml");
    std::fs::write(
        &config,
        r#"
            temperatures = [600.0]
            [system]
            name = "the same states in one coordinate"
            [model]
            kind = "diabatic"
            masses_amu = [12.0]
            [model.states]
            kind = "polynomial"
            file = "potlibc-states.json"
            reactant = "spring"
            product = "line"
        "#,
    )
    .expect("write config");
    let line = &rows(&run("golden-rule", &config))[0];
    let found = golden_rule(&libraries()[1], "three-states", &["M", "H"], [1, 3]);
    let molecule = &rows(&found)[0];
    let ratio = |field: &str| {
        let rate = |row: &serde_json::Value| row[field].as_f64().expect("rate");
        rate(molecule) / rate(line)
    };
    let inertia = (2.930_6_f64 / 2.5).powi(2);
    for field in ["rate_per_s", "classical_rate_per_s"] {
        let error = ratio(field) / inertia - 1.0;
        assert!(error.abs() < 0.03, "{field}: {error}");
    }
    // From the wave functions of every angular momentum with the coupling inside the integral, by
    // Numerov's method and by the Green's function of the product. The coupling at the crossing
    // alone gives 11.38409.
    let exact = 11.382_07;
    let [found, error] = ["ln_rate", "ln_rate_error"].map(|field| {
        let number = molecule[field].as_f64();
        number.unwrap_or_else(|| panic!("{molecule}"))
    });
    assert_eq!(molecule["status"], "ok");
    assert!(error < 1.5e-3, "{error}");
    assert!((found - exact).abs() < error, "{found} {error}");
}

/// Two surfaces with the same harmonic vibrations, one with less room for its bend. The bond
/// lengths and the angle have the volume `sin(angle)`, and the classical integral over it has
/// the coupling that grows with the bend.
#[test]
fn a_linear_crossing_has_the_integral_over_its_bend() {
    let beta = 1.0 / (3.166_811_563_455_6e-6 * 600.0);
    let [tight, wide] = [("tight-bend", 0.08), ("wide-bend", 0.02)].map(|(surface, wall)| {
        let atoms = ["C", "O", "S"];
        let instanton = "state_sum = false";
        let found = golden_rule_with(&libraries()[1], surface, &atoms, [1, 2], 24.0, instanton);
        let row = rows(&found)[0].clone();
        let bend = row["reach"]["bend"]["ln_factor"].as_f64().expect("bend");
        assert!(row["reach"]["ln_error"].is_number(), "{row}");
        let step = 1e-4;
        let integral = |power: i32| {
            let terms = (0..20_000).map(|k| {
                let u = (f64::from(k) + 0.5) * step;
                step * (-beta * (0.003 * u + wall * u * u)).exp() * (1.0 + u).powi(power)
            });
            (0.003 * beta * terms.sum::<f64>()).ln()
        };
        let expected = integral(2);
        assert!((bend - expected).abs() < 0.05, "{bend} and {expected}");
        // The reactant has the same bend without the coupling.
        let near_line = &row["channels"][0]["near_line"];
        assert!(near_line["crossing"].is_null(), "{near_line}");
        let own = near_line["reactant"]["ln_factor"].as_f64().expect("bend");
        let expected = integral(0);
        assert!((own - expected).abs() < 0.01, "{own} and {expected}");
        (row, bend - own)
    });
    for field in ["rate_per_s", "classical_rate_per_s"] {
        let rate = |row: &serde_json::Value| row[field].as_f64().expect("rate");
        let ratio = (rate(&tight.0) / rate(&wide.0)).ln();
        let expected = tight.1 - wide.1;
        assert!(
            (ratio - expected).abs() < 1e-4,
            "{field}: {ratio} and {expected}"
        );
        assert!(ratio < -0.1, "{ratio}");
    }
}

/// The integral over the bend of the crossing does not stretch the second bond, so it is known also
/// where the surface has no energies for the thermal width of that bond. That of the reactant has to
/// know how far the bonds are from harmonic, and the row does without it.
#[test]
fn a_surface_that_ends_beside_the_bend_keeps_its_integral() {
    let [whole, short] = ["tight-bend", "short-bend"].map(|surface| {
        let found = golden_rule_with(
            &libraries()[1],
            surface,
            &["C", "O", "S"],
            [1, 2],
            24.0,
            "state_sum = false",
        );
        rows(&found)[0].clone()
    });
    let number = |value: &serde_json::Value| value.as_f64().expect("number");
    let factor = |row: &serde_json::Value| number(&row["reach"]["bend"]["ln_factor"]);
    assert!((factor(&short) - factor(&whole)).abs() < 1e-6);
    let own = number(&whole["channels"][0]["near_line"]["reactant"]["ln_factor"]);
    let apart = number(&short["ln_rate"]) - number(&whole["ln_rate"]);
    assert!((apart - own).abs() < 1e-6, "{apart} and {own}");
    assert_eq!(short["status"], "approximate");
    let left = short["reach"]["not_covered"].to_string();
    assert!(left.contains("harmonic is not known"), "{left}");
}

/// The row has the rate of the sum, and the instanton stands beside it as it is without the sum.
/// The product is bound. With atoms of 2 u what has passed comes back, and the row has the size of
/// the first pass. With 6 u it stays at 0.71 of the first pass, and this is the rate. The logarithms
/// of both are from the levels of another program. With heavy atoms the sum is too large, and the row
/// keeps the instanton.
#[test]
fn three_atoms_have_the_sum_over_their_quantum_states() {
    let row = |mass, keys| {
        let atoms = ["C", "O", "S"];
        let output = golden_rule_with(&libraries()[1], "two-wells", &atoms, [1, 2], mass, keys);
        rows(&output)[0].clone()
    };
    let number = |value: &serde_json::Value| value.as_f64().expect("a number");
    let [alone, both] = ["state_sum = false", ""].map(|keys| row(2.0, keys));
    assert!(alone.get("state_sum").is_none());
    let sum = &both["state_sum"];
    for field in [
        "status",
        "rate_per_s",
        "ln_rate",
        "ln_rate_error",
        "warning",
    ] {
        assert_eq!(sum["instanton"][field], alone[field], "{field}");
    }
    for field in ["ln_rate", "ln_rate_error"] {
        assert_eq!(both[field], sum[field], "{field}");
    }
    let error = number(&both["ln_rate"]) - 15.137;
    assert!(error.abs() < 0.05, "{error}");
    assert_eq!(both["ln_rate"], sum["first_pass"]["ln_rate"]);
    assert_eq!(sum["first_pass"]["settles"], false);
    assert!((number(&both["rate_per_s"]).ln() - number(&both["ln_rate"])).abs() < 1e-12);
    assert!(both["ln_rate_error"].is_null());
    let ratio = number(&both["rate_per_s"]) / number(&both["classical_rate_per_s"]);
    assert!((ratio / number(&both["ratio_to_classical"]) - 1.0).abs() < 1e-12);
    assert_eq!(both["status"], "approximate");
    let warning = both["warning"].as_str().expect("a warning");
    for part in ["no sharp rate is defined", "the size of this first pass"] {
        assert!(warning.contains(part), "{warning}");
    }
    assert_eq!(sum["reactant_levels"], true);
    assert!(!warning.contains("hydrogen"), "{warning}");

    let settled = row(6.0, "");
    assert!(
        settled["status"] == "ok" && settled["warning"].is_null(),
        "{settled:#}"
    );
    let error = number(&settled["ln_rate"]) - 12.460;
    assert!(error.abs() < 0.05, "{error}");
    let pass = &settled["state_sum"]["first_pass"];
    assert_eq!(pass["settles"], true);
    let words = pass["rate_is"].as_str().expect("words");
    assert!(
        words.starts_with("what has passed and stays about the same"),
        "{words}"
    );

    let heavy = row(60.0, "");
    let reason = heavy["state_sum"]["refusal"]["reason"].as_str();
    assert!(
        reason.is_some_and(|reason| reason.contains("at most")),
        "{reason:?}"
    );
    assert!(heavy["rate_per_s"].is_f64() && heavy["state_sum"]["instanton"].is_null());
}

/// The force constants are 0.005 and 1.6 k_BT, and the harmonic partition function is 550 and 3
/// times too large. The instanton has the integral over the bend. The sum over quantum states has
/// the levels of the soft one. The flat one is no single well on the grid, so the sum has the
/// integral too, and its distance from the levels is in the error. The product is bound, and the
/// row has the first pass. The rate of the soft one is from the levels of another program.
#[test]
fn a_wide_bend_of_the_reactant_is_neither_harmonic_in_the_instanton_nor_in_the_sum() {
    let beta = 1.0 / (3.166_811_563_455_6e-6 * 600.0);
    for (surface, slope) in [("flat-reactant", 1e-5), ("soft-reactant", 3e-3)] {
        let atoms = ["C", "O", "S"];
        let output = golden_rule_with(&libraries()[1], surface, &atoms, [1, 2], 2.0, "");
        let row = &rows(&output)[0];
        let number = |value: &serde_json::Value| value.as_f64().expect("a number");
        assert_eq!(row["ln_rate"], row["state_sum"]["ln_rate"]);
        assert!(
            !row.to_string().contains("harmonic bend S-O-C is"),
            "{row:#}"
        );
        let own = &row["channels"][0]["near_line"]["reactant"];
        let sum = &row["state_sum"];
        let flat = surface == "flat-reactant";
        assert_eq!(sum["reactant_levels"], !flat);
        assert_eq!(sum["reactant_over_all_angles"], flat);
        if flat {
            assert_eq!(&sum["reactant"], own);
            assert!(number(&sum["error"]["partition"]) < 0.2, "{sum:#}");
        } else {
            assert!(sum["reactant"].is_null(), "{sum:#}");
            let error = number(&row["ln_rate"]) - 13.434;
            assert!(error.abs() < 0.05, "{error}");
        }
        let step = 1e-4;
        let terms = (0..20_000).map(|k| {
            let u = (f64::from(k) + 0.5) * step;
            step * (-beta * (slope * u + 0.02 * u * u)).exp()
        });
        // The factor is over the harmonic bend of the rate, whose force constant is not `slope`
        // where the fourth order is larger. All atoms have 2 u and the bonds 2.5 and 2 bohr.
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON");
        let wavenumber = number(&report["molecule"]["reactant_frequencies_cm1"][0]);
        let turn = 0.4_f64.powi(2) + 0.5_f64.powi(2) + 0.9_f64.powi(2);
        let stiffness = (wavenumber / 219_474.631).powi(2) * 2.0 * 1822.888_486 / turn;
        let expected = (stiffness * beta * terms.sum::<f64>()).ln();
        let off = (number(&own["ln_factor"]) - expected).abs();
        assert!(off < number(&own["ln_error"]) && off < 0.02, "{off}: {own}");
    }
}

/// The harmonic bend and the turn of a reactant 8 degrees off its line have 2.58 times its
/// partition function, which a path integral on the same surface has given. The sum is over the
/// levels of the reactant and has no factor for this. The product is bound, and the row has the
/// first pass. The other value is from the levels of another program.
#[test]
fn a_reactant_that_is_almost_straight_has_its_own_partition_function_in_the_sum() {
    let atoms = ["C", "O", "S"];
    let output = golden_rule_with(&libraries()[1], "almost-straight", &atoms, [1, 2], 2.0, "");
    let row = &rows(&output)[0];
    let number = |value: &serde_json::Value| value.as_f64().expect("a number");
    let error = number(&row["ln_rate"]) - 14.676;
    assert!(error.abs() < 0.05, "{row:#}");
    assert!(row["state_sum"]["reactant"].is_null());
    assert_eq!(row["state_sum"]["reactant_levels"], true);
    assert_eq!(row["ln_rate"], row["state_sum"]["ln_rate"]);
}

/// The way from the crossing goes down to a well 0.0309 hartree below the minimum of the file.
/// Without the sum the instanton counts from this minimum too. A reactant with two wells has the
/// harmonic partition function, and the row of a light molecule says that its error is not sure.
#[test]
fn a_lower_well_on_the_way_to_the_crossing_leaves_the_error_open() {
    let atoms = ["C", "O", "S"];
    for keys in ["", "state_sum = false"] {
        let output = golden_rule_with(&libraries()[1], "lower-well", &atoms, [1, 2], 2.0, keys);
        let row = &rows(&output)[0];
        assert_eq!(row["status"], "approximate", "{row:#}");
        assert!(row["rate_per_s"].is_f64() && row["ln_rate_error"].is_null());
        let warning = row["warning"].as_str().expect("a warning");
        for part in ["lower well", "19.40 kcal/mol (16.3 k_B T)", "C 1 and O 2"] {
            assert!(warning.contains(part), "{warning}");
        }
        if keys.is_empty() {
            assert_eq!(row["state_sum"]["reactant_levels"], false, "{row:#}");
            assert!(warning.contains("hydrogen or deuterium"), "{warning}");
        }
    }
    let output = golden_rule_with(&libraries()[1], "two-wells", &atoms, [1, 2], 2.0, "");
    let warning = rows(&output)[0]["warning"].to_string();
    assert!(!warning.contains("lower well"), "{warning}");
}

#[test]
fn states_that_a_surface_does_not_have_are_refused() {
    let [old, new] = libraries();
    let message = |library, surface, atoms, states| {
        let output = golden_rule(library, surface, atoms, states);
        assert_eq!(output.status.code(), Some(2), "{surface} {states:?}");
        String::from_utf8(output.stderr).expect("UTF-8")
    };
    let pair: &[&str] = &["M", "H"];
    for (states, wrong) in [
        ([1, 4], "1 and 4"),
        ([0, 1], "0 and 1"),
        ([3, 3], "3 and 3"),
    ] {
        let text = message(new, "three-states", pair, states);
        assert!(text.contains("the diabatic states 1 to 3"), "{text}");
        assert!(text.contains(wrong), "{text}");
    }
    let text = message(new, "free-pair", &["H", "H"], [1, 2]);
    assert!(
        text.contains("one surface without diabatic states"),
        "{text}"
    );
    let text = message(old, "three-states", pair, [1, 3]);
    assert!(text.contains("need potlibc 0.3.0 or later"), "{text}");
    let text = message(new, "three-states", &["H", "M"], [1, 3]);
    assert!(text.contains("for the atoms M H in this order"), "{text}");
}

/// Exact ln κ of collinear D + D2 on CCI from quantum scattering in
/// hyperspherical coordinates, which uses no orbit. It is over the partition function of
/// the real D2, as the corrected rate is.
#[test]
#[ignore = "needs potlibc with its cci plugin: set POTLIBC_LIBRARY and POTLIBC_PLUGIN_DIR"]
fn the_first_order_correction_holds_the_exact_rate_of_collinear_d_and_d2() {
    let exact = [
        (500.0, 0.353),
        (256.0, 1.048),
        (228.0, 1.289),
        (100.0, 8.529),
    ];
    let library = std::env::var("POTLIBC_LIBRARY").expect("POTLIBC_LIBRARY");
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("potlibc-collinear");
    std::fs::create_dir_all(&directory).expect("create the directory of the case");
    // The flag 6 holds y and z of an atom.
    std::fs::write(
        directory.join("saddle.con"),
        "D + D2 saddle\n{\"con_spec_version\":2}\n80.0 80.0 80.0\n90.0 90.0 90.0\n\
         0 0\n0 0 1\n1\n3\n2.01410177812\nH\nCoordinates of Component 1\n\
         39.0701337878803 40.0 40.0 6 0\n40.0 40.0 40.0 6 1\n40.9298662121197 40.0 40.0 6 2\n",
    )
    .expect("write geometry");
    let config = directory.join("config.toml");
    let temperatures = exact.map(|(temperature, _)| temperature);
    std::fs::write(
        &config,
        format!(
            r#"
                temperatures = {temperatures:?}
                [system]
                name = "collinear D + D2"
                geometry = "saddle.con"
                molecule = true
                [pes]
                kind = "potlibc"
                surface = "cci"
                library = "{library}"
                [[anharmonic.reactants]]
                name = "D"
                atoms = [2]
                [[anharmonic.reactants]]
                name = "D2"
                atoms = [0, 1]
                [output]
                format = "json"
            "#
        ),
    )
    .expect("write config");
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("rate")
        .arg(&config)
        .output()
        .expect("run spectral-instanton");
    let rows = rows(&output);
    assert_eq!(rows.len(), exact.len());
    for (row, (temperature, exact)) in rows.iter().zip(exact) {
        assert_eq!(row["temperature_k"], temperature);
        let part = &row["anharmonic"];
        let bar = part["bar"]["next_order"].as_f64().expect("next order")
            + part["bar"]["numerical"].as_f64().expect("numerical error");
        let error = (part["ln_kappa"].as_f64().expect("corrected rate") - exact).abs();
        assert!(error < bar, "{temperature} K: {error} outside {bar}");
        if temperature > 210.0 {
            assert!(error < 0.08, "{temperature} K: {error}");
        }
    }
}
