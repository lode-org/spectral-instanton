//! The command line: its documented examples, its report and its refusals.

use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use generic_pes_rate::{beta_from_kelvin, crossover_temperature, AMU_AU};
use serde_json::Value;

const ECKART: &str = include_str!("../examples/eckart.toml");
const COMMAND: &str = include_str!("../examples/command.toml");
const SURFACE: &str = include_str!("../examples/eckart_surface.py");

/// The barrier of both examples and the spring of the second one.
const BARRIER: f64 = 0.0156;
const WIDTH: f64 = 0.9;
const SPRING: f64 = 0.04;
const MASS: f64 = 1.00782503207 * AMU_AU;

fn examples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples")
}

/// An empty directory of the build.
fn empty_directory(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).expect("directory");
    path
}

fn run(directory: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_generic-pes-rate"))
        .args(arguments)
        .current_dir(directory)
        .output()
        .expect("run generic-pes-rate")
}

fn messages(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn json(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", messages(output)))
}

fn rows(report: &Value) -> &[Value] {
    report["results"].as_array().expect("rows")
}

fn number(row: &Value, key: &str) -> f64 {
    row[key].as_f64().unwrap_or_else(|| panic!("{key}: {row}"))
}

/// Up to the rounding of a formula and of the reader of the JSON report.
fn equal(found: f64, expected: f64) -> bool {
    (found - expected).abs() <= 1.0e-13 * expected.abs()
}

fn omega() -> f64 {
    (2.0 * BARRIER / MASS).sqrt() / WIDTH
}

/// Below the crossover `ln κ = ln(2 √(π α/b)) + α (b − 1)²/b`, `α = 2πV/ω`,
/// `b = T_c/T`, with or without the harmonic coordinate.
fn assert_closed_form(row: &Value) {
    let b = crossover_temperature(omega()) / number(row, "temperature_k");
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["certified"], true, "{row}");
    assert!(row["refusal"].is_null(), "{row}");
    assert_eq!(row["regime"], if b > 1.0 { "below" } else { "above" });
    let bar = number(row, "uncertainty");
    assert!(bar > 0.0 && bar <= 1.0e-6, "{row}");
    if b > 1.0 {
        let alpha = 2.0 * PI * BARRIER / omega();
        let exact = (2.0 * (PI * alpha / b).sqrt()).ln() + alpha * (b - 1.0).powi(2) / b;
        let error = number(row, "ln_kappa") - exact;
        println!("b={b:.2} error={error:.1e} bar={bar:.1e}");
        assert!(error.abs() <= bar, "{error:.2e} {row}");
        assert!(number(row, "cosines") >= 4.0);
    } else {
        assert!(row["cosines"].is_null(), "{row}");
    }
}

#[test]
fn the_documented_examples_give_the_closed_form() {
    let elsewhere = empty_directory("examples");
    let stable = (SPRING / MASS).sqrt();
    for (name, frequencies) in [("eckart.toml", vec![]), ("command.toml", vec![stable])] {
        let path = examples().join(name);
        let output = run(&elsewhere, &[path.to_str().expect("UTF-8")]);
        assert_eq!(output.status.code(), Some(0), "{}", messages(&output));
        let report = json(&output);
        assert_eq!(report["schema_version"], 1);
        assert_eq!(report["crate_version"], env!("CARGO_PKG_VERSION"));
        let temperatures: Vec<f64> = rows(&report)
            .iter()
            .map(|row| number(row, "temperature_k"))
            .collect();
        assert_eq!(temperatures, [300.0, 200.0, 100.0, 50.0]);
        for row in rows(&report) {
            let beta = beta_from_kelvin(number(row, "temperature_k"));
            assert!(equal(number(row, "beta"), beta), "{row}");
            assert_closed_form(row);
        }
        let saddle = &report["saddle"];
        for (key, expected) in [
            ("unstable_frequency", omega()),
            ("barrier", BARRIER),
            ("crossover_temperature_k", crossover_temperature(omega())),
        ] {
            assert!(equal(number(saddle, key), expected), "{key}: {saddle}");
        }
        let found = saddle["stable_frequencies"].as_array().expect("list");
        assert_eq!(found.len(), frequencies.len());
        for (found, expected) in found.iter().zip(frequencies) {
            assert!(equal(found.as_f64().expect("number"), expected), "{saddle}");
        }
    }
}

#[test]
fn the_readme_shows_the_examples_and_what_the_first_one_prints() {
    let readme = include_str!("../README.md");
    for example in [ECKART, COMMAND, SURFACE] {
        assert!(readme.contains(example), "not in the README:\n{example}");
    }
    let report = json(&run(&examples(), &["eckart.toml"]));
    for row in rows(&report) {
        let temperature = format!("| {:.1} |", number(row, "temperature_k"));
        let line = readme.lines().find(|line| line.starts_with(&temperature));
        let cells: Vec<&str> = line.expect("a line of the table").split('|').collect();
        let [_, _, regime, ln_kappa, uncertainty, cosines, _] = cells[..] else {
            panic!("{cells:?}");
        };
        assert_eq!(regime.trim(), row["regime"]);
        let bar = number(row, "uncertainty");
        let printed: f64 = ln_kappa.trim().parse().expect("number");
        assert!((printed - number(row, "ln_kappa")).abs() <= bar, "{row}");
        // Rounding is a part of the bar and differs between machines.
        let printed: f64 = uncertainty.trim().parse().expect("number");
        assert!((printed / bar).log2().abs() <= 1.0, "{row}");
        assert_eq!(cosines.trim().parse().ok(), row["cosines"].as_u64());
    }
}

/// Where the program of the second example begins to answer.
const LOOP: &str = "for request in sys.stdin:\n";

/// Gives the pipes of a program the size of one page, where that is possible.
const NARROW: &str = r#"
if sys.platform == "linux":
    import fcntl

    for pipe in (sys.stdin, sys.stdout):
        fcntl.fcntl(pipe, 1031, 4096)  # F_SETPIPE_SZ
"#;

/// The longest path has 1025 geometries, a request of 26 kB and an answer of
/// 86 kB. The program answers while it reads, so neither fits into its pipe
/// before the other one is read.
#[test]
fn a_long_path_passes_through_the_pipes() {
    let directory = empty_directory("long");
    let program = SURFACE.replace(LOOP, &format!("{NARROW}\n{LOOP}"));
    assert_ne!(program, SURFACE);
    fs::write(directory.join("eckart_surface.py"), program).expect("surface");
    fs::write(directory.join("long.toml"), COMMAND).expect("input");
    let output = run(&directory, &["long.toml", "--temperatures", "11.5"]);
    assert_eq!(output.status.code(), Some(0), "{}", messages(&output));
    let report = json(&output);
    assert_closed_form(&rows(&report)[0]);
    let evaluations = &report["evaluations"];
    let (calls, geometries) = (
        number(evaluations, "calls"),
        number(evaluations, "geometries"),
    );
    assert!(geometries > 10_000.0 && calls < 500.0, "{evaluations}");
}

#[test]
fn the_csv_report_has_the_rows_of_the_json_report() {
    let directory = empty_directory("csv");
    let example = examples().join("eckart.toml");
    let mut arguments = vec![
        example.to_str().expect("UTF-8"),
        "--temperatures",
        "50,250,100",
    ];
    let report = json(&run(&directory, &arguments));
    arguments.extend(["--format", "csv", "--output", "rates.csv"]);
    let written = run(&directory, &arguments);
    assert_eq!(written.status.code(), Some(0), "{}", messages(&written));
    assert!(written.stdout.is_empty());
    let mut table = csv::Reader::from_path(directory.join("rates.csv")).expect("table");
    let header = table.headers().expect("header").clone();
    let lines: Vec<csv::StringRecord> = table.records().map(|line| line.expect("line")).collect();
    assert_eq!(lines.len(), 3);
    for (line, row) in lines.iter().zip(rows(&report)) {
        for (key, cell) in header.iter().zip(line) {
            let expected = match key {
                "system" => &report["system"],
                "refusal_kind" | "refusal_reason" => &Value::Null,
                key => &row[key],
            };
            match expected {
                Value::Null => assert_eq!(cell, "", "{key}"),
                Value::Number(value) => {
                    let value = value.as_f64().expect("number");
                    assert!(equal(cell.parse().expect("number"), value), "{key}: {cell}");
                }
                Value::String(text) => assert_eq!(cell, text, "{key}"),
                other => assert_eq!(cell, other.to_string(), "{key}"),
            }
        }
    }
    // From warm to cold.
    let temperatures: Vec<&str> = lines.iter().map(|line| &line[1]).collect();
    assert_eq!(temperatures, ["250.0", "100.0", "50.0"]);
}

#[test]
fn the_input_file_may_name_the_report() {
    let directory = empty_directory("named");
    let elsewhere = empty_directory("named-elsewhere");
    let input = directory.join("barrier.toml");
    let path = input.to_str().expect("UTF-8");
    let with_output =
        |path: &str| format!("{ECKART}\n[output]\nformat = \"csv\"\npath = \"{path}\"\n");
    fs::write(&input, with_output("rates.csv")).expect("input");

    let output = run(&elsewhere, &[path]);
    assert_eq!(output.status.code(), Some(0), "{}", messages(&output));
    assert!(output.stdout.is_empty());
    let table = fs::read_to_string(directory.join("rates.csv")).expect("report");
    assert_eq!(table.lines().count(), 5);

    // `-` is standard output, on the command line and in the file.
    fs::remove_file(directory.join("rates.csv")).expect("remove");
    let output = run(&elsewhere, &[path, "--output", "-"]);
    assert_eq!(String::from_utf8_lossy(&output.stdout), table);
    fs::write(&input, with_output("-")).expect("input");
    let output = run(&elsewhere, &[path]);
    assert_eq!(String::from_utf8_lossy(&output.stdout), table);
    let output = run(&elsewhere, &[path, "--format", "json"]);
    assert_eq!(rows(&json(&output)).len(), 4);
    assert_eq!(fs::read_dir(&directory).expect("directory").count(), 1);

    let output = run(&elsewhere, &[path, "--output", "missing/rates.csv"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(messages(&output).contains("missing is not a directory"));
}

#[test]
fn an_unusable_input_ends_with_status_two_and_a_reason() {
    let directory = empty_directory("unusable");
    let python = r#"["python3", "eckart_surface.py"]"#;
    // The program of the second example replaced by a line of the shell.
    let shell = |script: &str| {
        let line = format!(r#"["sh", "-c", "{script}"]"#);
        COMMAND.replace(python, &line)
    };
    let silent = shell("cat > /dev/null");
    fs::write(directory.join("eckart_surface.py"), SURFACE).expect("surface");
    let cases = [
        (
            ECKART.replace("temperatures", "temperature"),
            "unknown field `temperature`",
        ),
        (
            ECKART.replace("width = 0.9", "width = 0.9\nopacity = 12.0"),
            "unknown field `opacity`",
        ),
        (
            ECKART.replace("schema_version = 1", "schema_version = 2"),
            "schema_version is 2",
        ),
        (
            ECKART.replace("temperatures = [300.0, 200.0, 100.0, 50.0]", ""),
            "no temperatures",
        ),
        (
            ECKART.replace("50.0]", "0.0]"),
            "temperature 0 K is not finite and positive",
        ),
        (
            ECKART.replace("[1.00782503207]", "[1.0, 1.0]"),
            "2 masses for 1 coordinates",
        ),
        (
            ECKART.replace("[1.00782503207]", "[-1.0]"),
            "masses must be finite and strictly positive",
        ),
        (
            ECKART.replace("width = 0.9", "width = 0.0"),
            "must be finite and positive",
        ),
        (
            COMMAND.replace("saddle = [0.0, 0.0]\n", ""),
            "missing field `saddle`",
        ),
        (
            COMMAND.replace("saddle = [0.0,", "saddle = [0.3,"),
            "the saddle is not a stationary point",
        ),
        (
            COMMAND.replace("[[-36.0, 0.0]]", "[[-36.0]]"),
            "a minimum does not match",
        ),
        (
            COMMAND.replace("[[-36.0, 0.0]]", "[[0.0, 0.0]]"),
            "Morse index 1, expected 0",
        ),
        (COMMAND.replace(python, "[]"), "pes.command is empty"),
        (
            COMMAND.replace(python, r#"["./no-such-program"]"#),
            "`./no-such-program` cannot be started",
        ),
        (
            shell("exit 7"),
            "ended with exit status: 7 after 0 of 1 geometries",
        ),
        (
            shell("read n; read x; echo ready; cat > /dev/null"),
            r#"wrote "ready" where a number was expected"#,
        ),
        (
            shell("read n; read x; echo 1 0 0; cat > /dev/null"),
            "a line of 3 numbers instead of 7",
        ),
        (
            shell(r"read n; read x; printf '1 0 0 1 0 0 1\\n1 0 0 1 0 0 1\\n'; cat > /dev/null"),
            "more lines than geometries",
        ),
        (
            shell("read n; read x; echo nan 0 0 1 0 0 1; cat > /dev/null"),
            "the potential energy is not finite",
        ),
        (
            format!("{silent}timeout_s = 1\n"),
            "wrote no line in 1 s (pes.timeout_s) for geometry 1 of 1, which is `0e0 0e0`",
        ),
        (
            format!("{COMMAND}timeout_s = 0.0\n"),
            "pes.timeout_s must be a positive number",
        ),
        (
            format!("{COMMAND}timeout_s = -1.0\n"),
            "pes.timeout_s must be a positive number",
        ),
        (
            format!("{COMMAND}timeout_s = nan\n"),
            "pes.timeout_s must be a positive number",
        ),
        (
            format!("{COMMAND}timeout_s = inf\n"),
            "pes.timeout_s must be a positive number",
        ),
    ];
    for (index, (text, reason)) in cases.iter().enumerate() {
        let name = format!("{index}.toml");
        fs::write(directory.join(&name), text).expect("input");
        let output = run(&directory, &[&name]);
        assert_eq!(output.status.code(), Some(2), "{reason}: {output:?}");
        assert!(output.stdout.is_empty(), "{reason}");
        let said = messages(&output);
        assert!(said.contains(reason), "{reason}: {said}");
    }
    let output = run(&directory, &["missing.toml"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(messages(&output).contains("missing.toml"));
    let output = run(&directory, &["0.toml", "--temperature", "300"]);
    assert_eq!(output.status.code(), Some(2));
}

/// Without its spring the second coordinate moves freely, and the determinant
/// of the orbit has a zero for which there is no factor.
#[test]
fn a_report_without_a_rate_ends_with_status_three() {
    let directory = empty_directory("refused");
    let free = SURFACE.replace("0.9, 0.04", "0.9, 0.0");
    assert_ne!(free, SURFACE);
    fs::write(directory.join("eckart_surface.py"), free).expect("surface");
    fs::write(directory.join("free.toml"), COMMAND).expect("input");

    let output = run(&directory, &["free.toml", "--temperatures", "100,50"]);
    assert_eq!(output.status.code(), Some(3), "{}", messages(&output));
    assert!(messages(&output).contains("every temperature was refused"));
    let report = json(&output);
    assert_eq!(rows(&report).len(), 2);
    for row in rows(&report) {
        assert_eq!(row["status"], "refused");
        assert_eq!(row["certified"], false);
        for key in ["ln_kappa", "uncertainty", "cosines"] {
            assert!(row[key].is_null(), "{row}");
        }
        assert_eq!(row["refusal"]["kind"], "invalid-input");
        let reason = row["refusal"]["reason"].as_str().expect("reason");
        assert!(reason.contains("1 of 2 coordinates are free"), "{reason}");
    }

    // Above the crossover the free coordinate does no harm.
    let output = run(
        &directory,
        &["free.toml", "--temperatures", "300,100", "--format", "csv"],
    );
    assert_eq!(output.status.code(), Some(0), "{}", messages(&output));
    let mut table = csv::Reader::from_reader(&output.stdout[..]);
    let lines: Vec<csv::StringRecord> = table.records().map(|line| line.expect("line")).collect();
    assert_eq!(&lines[0][4], "ok");
    assert_eq!(&lines[1][4], "refused");
    assert_eq!(&lines[1][5], "");
    assert_eq!(&lines[1][9], "invalid-input");
    assert!(lines[1][10].contains("free"));
}

/// The second example with a program that fails at its 27th request, which is
/// the first one at 100 K.
fn assert_half_done(output: &Output, failure: &str) {
    assert_eq!(output.status.code(), Some(0), "{}", messages(output));
    let report = json(output);
    assert_eq!(report["evaluations"]["calls"], 26);
    let [above, warm, rest @ ..] = rows(&report) else {
        panic!("{report}");
    };
    assert_closed_form(above);
    assert_closed_form(warm);
    assert_eq!(rest.len(), 2);
    for row in rest {
        assert_refused_by_the_surface(row, failure);
    }
}

fn assert_refused_by_the_surface(row: &Value, failure: &str) {
    assert_eq!(row["refusal"]["kind"], "surface", "{row}");
    let reason = row["refusal"]["reason"].as_str().expect("reason");
    assert!(reason.contains(failure), "{reason}");
}

#[test]
fn a_program_that_stops_leaves_the_rates_that_were_done() {
    let directory = empty_directory("stopped");
    let stopping = SURFACE.replace(
        LOOP,
        "for count, request in enumerate(sys.stdin):\n    if count == 26:\n        sys.exit(\"out of memory\")\n",
    );
    assert_ne!(stopping, SURFACE);
    fs::write(directory.join("eckart_surface.py"), stopping).expect("surface");
    fs::write(directory.join("stopped.toml"), COMMAND).expect("input");

    let output = run(&directory, &["stopped.toml"]);
    // The last words of the program on its standard error.
    assert!(messages(&output).contains("out of memory"));
    assert_half_done(
        &output,
        "eckart_surface.py` ended with exit status: 1 after 0 of",
    );
}

/// The limit counts from line to line: the first path takes longer than that,
/// and a program that stops in the middle of an answer is given up.
#[test]
fn a_silent_program_is_given_up_and_a_slow_one_is_not() {
    let directory = empty_directory("silent");
    let (surface, _) = SURFACE.split_once(LOOP).expect("loop");
    let answers = r#"
import time

for count, request in enumerate(sys.stdin):
    geometries, coordinates = map(int, request.split())
    for index in range(geometries):
        if count == 2:
            time.sleep(12 / geometries)
        if count == 26 and index == 1:
            sys.stdin.read()
            sys.exit()
        x, y = map(float, sys.stdin.readline().split())
        print(*surface(x, y), flush=True)
"#;
    let program = format!("{surface}{answers}");
    fs::write(directory.join("eckart_surface.py"), program).expect("surface");
    let input = format!("{COMMAND}timeout_s = 10.0\n");
    fs::write(directory.join("silent.toml"), input).expect("input");

    let output = run(&directory, &["silent.toml"]);
    assert_half_done(
        &output,
        "wrote no line in 10 s (pes.timeout_s) for geometry 2 of",
    );
    assert_eq!(json(&output)["pes"]["timeout_s"], 10.0);
}

/// The program of `pes.command` can have started the surface itself, as
/// `uv run` does. The signal that ends it has to reach the surface.
#[cfg(unix)]
#[test]
fn a_surface_behind_another_program_is_ended_with_it() {
    let directory = empty_directory("behind");
    let starter = r#"
import signal
import subprocess
import sys

surface = subprocess.Popen([sys.executable, "surface.py"])
signal.signal(signal.SIGTERM, lambda *_: surface.terminate())
sys.exit(surface.wait())
"#;
    let surface = r#"
import signal
import sys
import time

signal.signal(signal.SIGTERM, lambda *_: sys.exit("told to end"))
time.sleep(600)
"#;
    fs::write(directory.join("eckart_surface.py"), starter).expect("starter");
    fs::write(directory.join("surface.py"), surface).expect("surface");
    let input = format!("{COMMAND}timeout_s = 10.0\n");
    fs::write(directory.join("behind.toml"), input).expect("input");

    let output = run(&directory, &["behind.toml"]);
    let messages = messages(&output);
    assert_eq!(output.status.code(), Some(2), "{messages}");
    assert!(messages.contains("told to end"), "{messages}");
    assert!(
        messages.contains("wrote no line in 10 s (pes.timeout_s) for geometry 1 of 1"),
        "{messages}"
    );
}

/// The request has 19 kB, more than the pipe and the buffer of the program hold.
#[cfg(target_os = "linux")]
#[test]
fn a_program_that_leaves_its_request_unread_is_given_up() {
    let directory = empty_directory("unread");
    let program = SURFACE.replace(
        "    for _ in range(geometries):\n",
        "    if geometries > 700:
        print(\"0 0 0 1 0 0 1\\n\" * geometries, end=\"\", flush=True)
        time.sleep(600)
    for _ in range(geometries):\n",
    );
    assert_ne!(program, SURFACE);
    let program = program.replace(LOOP, &format!("{NARROW}\nimport time\n\n{LOOP}"));
    fs::write(directory.join("eckart_surface.py"), program).expect("surface");
    let input = format!("{COMMAND}timeout_s = 10.0\n");
    fs::write(directory.join("unread.toml"), input).expect("input");

    let output = run(&directory, &["unread.toml", "--temperatures", "11.5"]);
    assert_eq!(output.status.code(), Some(3), "{}", messages(&output));
    assert_refused_by_the_surface(
        &rows(&json(&output))[0],
        "did not read the whole request in 10 s (pes.timeout_s)",
    );
}
