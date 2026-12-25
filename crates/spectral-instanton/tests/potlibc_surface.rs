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
        for name in ["barrier", "stops", "water", "h3plusuno"] {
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
    let plugins = libraries()[0].parent().expect("directory of the stand-in");
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("scan")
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
fn the_interpolated_determinant_and_the_bend_integral_take_a_named_surface() {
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
    // One atom has no bend. The option is taken and the row says why.
    for row in rows(&barrier_with("barrier", "bend_integral = true")) {
        assert_eq!(row["status"], "ok", "{row}");
        let reason = row["bend"]["refusal"].as_str().expect("reason");
        assert!(reason.contains("free nonlinear molecule"), "{reason}");
    }
}

#[test]
fn a_surface_that_ends_its_process_or_gives_no_number_refuses_the_row() {
    for (surface, reason) in [
        ("stops", "(exit status 0)"),
        ("crashes", "(signal 6)"),
        ("not-finite", "non-finite result"),
    ] {
        // The path at 290 K does not reach the faulty geometries.
        let found = rows(&barrier(surface));
        assert_eq!(found[0]["status"], "ok", "{surface}");
        assert_eq!(found[1]["status"], "refused", "{surface}");
        assert!(found[1]["ln_kappa"].is_null());
        let found = found[1]["refusal"]["reason"].as_str().expect("reason");
        assert!(found.contains(reason), "{surface}: {found}");
    }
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
    assert!(lines
        .next()
        .expect("header")
        .ends_with(",charge,charge_note"));
    for line in lines {
        assert!(line.ends_with(&format!(",,{unknown}")), "{line}");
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

#[test]
fn a_published_geometry_does_not_make_the_system_periodic() {
    let config = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("potlibc-periodic.toml");
    std::fs::write(
        &config,
        format!(
            r#"
                temperatures = [290.0]
                [system]
                name = "stand-in"
                masses_amu = [1.0]
                periodic = true
                [pes]
                kind = "potlibc"
                surface = "barrier"
                library = "{}"
            "#,
            libraries()[1].display()
        ),
    )
    .expect("write config");
    let output = command(&config);
    let message = String::from_utf8(output.stderr).expect("UTF-8");
    assert_eq!(output.status.code(), Some(2), "{message}");
    assert!(message.contains("repeats along no axis"), "{message}");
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
        message.contains("closest of its 4 names are water"),
        "{message}"
    );
    let library = refusal(Path::new("/no/libpotlibc.so"), "water", "O H H", "");
    assert!(library.contains("set pes.library"), "{library}");
}
