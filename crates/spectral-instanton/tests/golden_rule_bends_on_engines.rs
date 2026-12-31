//! `golden-rule` for three atoms on engines with a reactant or a crossing point on a line, against
//! the classical rate, which is an integral over the two bonds and the angle.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

const BOHR: f64 = 0.529_177_210_903;
const AU_TIME: f64 = 2.418_884_326_585_7e-17;
const KB: f64 = 3.166_811_563e-6;
const KCAL: f64 = 1.0 / 627.509_474_063_1;
const DALTON: f64 = 1822.888_486_209;
/// Heavy atoms, so that the classical rate is exact within a few percent.
const MASSES: [f64; 3] = [400.0, 4800.0, 6400.0];
/// Hartree.
const COUPLING: f64 = 1e-4;
const HARTREE_CM1: f64 = 219_474.631_363_2;
/// Cosine of the angle of a bent structure.
const BENT: f64 = -0.866_025_403_784_438_6;

/// An energy at a place, which is both bonds and the cosine of the angle, with the slopes and the
/// curvatures there, in atomic units.
#[derive(Clone, Copy)]
struct State {
    energy: f64,
    at: [f64; 3],
    slope: [f64; 3],
    curvature: [f64; 3],
}

impl State {
    fn energy(&self, q: [f64; 3]) -> f64 {
        let along = |i: usize| {
            let d = q[i] - self.at[i];
            d * (self.slope[i] + 0.5 * self.curvature[i] * d)
        };
        self.energy + (0..3).map(along).sum::<f64>()
    }

    fn text(&self) -> String {
        let numbers = [self.at, self.slope, self.curvature].concat();
        let numbers = std::iter::once(self.energy).chain(numbers);
        let text: Vec<String> = numbers.map(|number| format!("{number:e}")).collect();
        text.join(" ")
    }
}

/// Both states with the minimum of the reactant and the crossing point.
struct Model {
    masses: [f64; 3],
    states: [State; 2],
    minimum: [f64; 3],
    crossing: [f64; 3],
}

/// The product has the slope of the reactant along the first bond at the crossing, times `steeper`.
fn inverted(steeper: f64, minimum: f64, crossing: f64, bends: [[f64; 2]; 2]) -> Model {
    let minimum = [2.1, 2.3, minimum];
    let crossing = [1.95, 2.3, crossing];
    let [[slope, curvature], of_product] = bends;
    let reactant = State {
        energy: 0.0,
        at: minimum,
        slope: [0.0, 0.0, slope],
        curvature: [0.45, 0.5, curvature],
    };
    let product = State {
        energy: reactant.energy(crossing),
        at: crossing,
        slope: [
            steeper * 0.45 * (crossing[0] - minimum[0]),
            0.0,
            of_product[0],
        ],
        curvature: [0.0, 0.5, of_product[1]],
    };
    Model {
        masses: MASSES,
        states: [reactant, product],
        minimum,
        crossing,
    }
}

/// In the normal regime, with the bend of the reactant given by the slope and the curvature in the
/// cosine on the line. A falling bend leaves the minimum off the line.
fn normal([slope, curvature]: [f64; 2], of_product: [f64; 2]) -> Model {
    let on_line = [2.1, 2.3, -1.0];
    let crossing = [2.3, 2.35, -1.0];
    let reactant = State {
        energy: 0.0,
        at: on_line,
        slope: [0.0, 0.0, slope],
        curvature: [0.45, 0.5, curvature],
    };
    let product = State {
        energy: reactant.energy(crossing),
        at: crossing,
        slope: [-0.072, -0.02, of_product[0]],
        curvature: [0.4, 0.45, of_product[1]],
    };
    let bent = if slope < 0.0 { slope / curvature } else { 0.0 };
    Model {
        masses: MASSES,
        states: [reactant, product],
        minimum: [2.1, 2.3, -1.0 - bent],
        crossing,
    }
}

impl Model {
    /// Sum over the first bond and the cosine. The second bond is the same in both states here, or
    /// it has its own grid.
    fn sums(&self, of_well: impl Fn(f64) -> f64, of_crossing: impl Fn(f64) -> f64) -> [f64; 2] {
        const BONDS: usize = 120;
        const COSINES: usize = 400;
        let [reactant, product] = self.states;
        let step = 1.5 / BONDS as f64;
        let bonds: Vec<f64> = (0..BONDS).map(|i| 1.6 + (i as f64 + 0.5) * step).collect();
        let (mut well, mut crossed) = (0.0, 0.0);
        for k in 0..COSINES {
            // More points next to the line.
            let place = (k as f64 + 0.5) / COSINES as f64;
            let z = -1.0 + 2.0 * place * place;
            let weight = 4.0 * place / COSINES as f64 * step;
            for b in &bonds {
                for a in (0..240).map(|i| 1.3 + (i as f64 + 0.5) * 1.9 / 240.0) {
                    let v = reactant.energy([a, *b, z]);
                    well += weight * a * a * b * b * of_well(v) * 1.9 / 240.0;
                }
                // The first bond where both states have the same energy.
                let from = reactant.at[0];
                let apart = from - product.at[0];
                let square = reactant.curvature[0] - product.curvature[0];
                let line = reactant.slope[0] - product.slope[0] - product.curvature[0] * apart;
                let gap = reactant.energy([from, *b, z]) - product.energy([from, *b, z]);
                let root = (line * line - 2.0 * square * gap).sqrt();
                for a in [root, -root].map(|root| from + (root - line) / square) {
                    if a > 1.3 && a < 3.2 {
                        let v = reactant.energy([a, *b, z]);
                        crossed += weight * a * a * b * b * of_crossing(v) / root;
                    }
                }
            }
        }
        [well, crossed]
    }

    fn classical_rate(&self, temperature: f64) -> f64 {
        let boltzmann = |v: f64| (-v / (KB * temperature)).exp();
        let [well, crossed] = self.sums(boltzmann, boltzmann);
        2.0 * std::f64::consts::PI * COUPLING * COUPLING * crossed / well / AU_TIME
    }

    /// The cumulative reaction probability with the whole rotation.
    fn classical_number(&self, energy: f64) -> f64 {
        let masses = self.masses.map(|mass| mass * DALTON);
        let turn = 2.0 * std::f64::consts::PI;
        let reduced = masses.iter().product::<f64>() / masses.iter().sum::<f64>();
        let states = reduced.powf(1.5) / turn.powi(3) * 2.0 * turn * turn;
        let [_, crossed] = self.sums(|_| 0.0, |v| (energy - v).max(0.0).powi(2) / 2.0);
        turn * turn * COUPLING * COUPLING * states * crossed
    }

    fn report(&self, name: &str, rows: &str, rotation: bool) -> Value {
        let folder: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("bends-{name}"));
        std::fs::create_dir_all(&folder).unwrap();
        let library = folder.join("three.so");
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_three_atoms.c");
        let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-shared", "-fPIC", "-O1", "-o"])
            .arg(&library)
            .arg(&source)
            .arg("-lm")
            .status()
            .expect("run the C compiler");
        assert!(built.success());
        let write = |file: &str, text: String| std::fs::write(folder.join(file), text).unwrap();
        for (file, [a, b, z]) in [
            ("minimum.xyz", self.minimum),
            ("crossing.xyz", self.crossing),
        ] {
            let across = a * (1.0 - z * z).max(0.0).sqrt() * BOHR;
            let [along, other] = [a * z * BOHR, b * BOHR];
            write(
                file,
                format!("3\n\nH {across:.12} 0 {along:.12}\nC 0 0 0\nO 0 0 {other:.12}\n"),
            );
        }
        write("reactant.txt", self.states[0].text());
        write("product.txt", self.states[1].text());
        let engine = library.display();
        write(
            "config.toml",
            format!(
                "schema_version = 1\n{rows}\n[system]\nname = \"three atoms\"\n[model]\n\
                 kind = \"molecule\"\nmasses_amu = {:?}\ncoupling_cm1 = {}\n\
                 rotation = {rotation}\n[model.surfaces]\nkind = \"rgpot\"\n\
                 minimum = \"minimum.xyz\"\ncrossing = \"crossing.xyz\"\n\
                 reactant = {{ engine = \"{engine}\", config = \"reactant.txt\" }}\n\
                 product = {{ engine = \"{engine}\", config = \"product.txt\" }}\n",
                self.masses,
                COUPLING * HARTREE_CM1
            ),
        );
        let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
            .arg("golden-rule")
            .arg(folder.join("config.toml"))
            .output()
            .unwrap();
        let errors = String::from_utf8_lossy(&output.stderr);
        serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {errors}"))
    }

    fn row(&self, name: &str) -> Value {
        self.report(name, "temperatures = [1000.0]", false)["results"][0].clone()
    }
}

fn number(row: &Value, key: &str) -> f64 {
    row[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key}: {row:#}"))
}

/// The bend gets softer or stiffer along the bonds, and no path of the integral over real time
/// leaves the line.
#[test]
fn an_inverted_crossing_on_a_line_has_the_classical_rate() {
    let model = inverted(1.6, -1.0, -1.0, [[0.4, 0.0]; 2]);
    let expected = model.classical_rate(1000.0);
    let row = model.row("straight");
    assert!(row["time_integral"]["surface_fit"].is_object(), "{row:#}");
    let off = (number(&row, "rate_per_s") / expected).ln().abs();
    assert!(
        off < number(&row, "ln_rate_error") && off < 0.3,
        "{off}: {row:#}"
    );
    let off = (number(&row, "classical_rate_per_s") / expected).ln().abs();
    assert!(off < 0.1, "{off}: {row:#}");
    // The crossing point a little off the line is the same molecule.
    let [a, b, _] = model.crossing;
    let near = Model {
        crossing: [a, b, -1.0 + 1e-6],
        ..model
    };
    let near = near.row("almost-straight");
    let off = (number(&near, "rate_per_s") / number(&row, "rate_per_s")).ln();
    assert!(off.abs() < 0.01, "{off}: {near:#}");
}

/// The integral over real time has the vibrations of the minimum, which a linear crossing of a bent
/// molecule does not have. The instanton with the factor for the bends has the rate.
#[test]
fn an_inverted_linear_crossing_of_a_bent_molecule_has_the_classical_rate() {
    let model = inverted(1.6, BENT, -1.0, [[0.0, 0.1], [-0.05, 0.08]]);
    let expected = model.classical_rate(1000.0);
    let row = model.row("bent-to-linear");
    assert!(row["time_integral"]["surface_fit"].is_null(), "{row:#}");
    for key in ["rate_per_s", "classical_rate_per_s"] {
        let off = (number(&row, key) / expected).ln().abs();
        assert!(
            off < 0.26 && off < number(&row, "ln_rate_error"),
            "{key} {off}: {row:#}"
        );
    }
}

/// The harmonic bend has no width from a slope of zero on, and is wrong up to several `k_B T`. The
/// first of the slopes is one of 3e-4 `k_B T`, the others are 0.57 and 4.1.
#[test]
fn a_reactant_with_a_flat_bend_has_the_classical_rate() {
    for (name, bend) in [
        ("flat", [1e-6, 0.1]),
        ("soft", [0.0018, 0.1]),
        ("wide", [0.013, 0.0]),
    ] {
        let model = normal(bend, [0.02, 0.083]);
        let expected = model.classical_rate(1000.0);
        let row = model.row(name);
        assert_eq!(row["status"], "ok", "{name}: {row:#}");
        assert_eq!(row["channels"][0]["near_line"]["over_all_angles"], true);
        for key in ["rate_per_s", "classical_rate_per_s"] {
            let off = (number(&row, key) / expected).ln().abs();
            let within = off < number(&row, "ln_rate_error") && off < 0.03;
            assert!(within, "{name}, {key}: {off} {row:#}");
        }
    }
}

/// The first place along a bend that is almost flat is as far away as its zero point, and there the
/// bond to a light atom is too steep. The integral over all angles needs no fourth order.
#[test]
fn a_rate_with_every_order_of_the_bend_has_no_warning_about_the_fourth() {
    let model = Model {
        masses: [6400.0, 4800.0, 20.0],
        ..normal([1e-6, 0.0], [0.02, 0.08])
    };
    let expected = model.classical_rate(1000.0);
    let row = model.row("flat-and-light");
    assert_eq!(row["status"], "ok", "{row:#}");
    assert_eq!(row["channels"][0]["near_line"]["over_all_angles"], true);
    assert!(row["warning"].is_null(), "{row:#}");
    let off = (number(&row, "rate_per_s") / expected).ln().abs();
    assert!(
        off < number(&row, "ln_rate_error") && off < 0.03,
        "{off}: {row:#}"
    );
}

/// The minimum leaves the line where the force constant changes its sign, and the rate must not
/// notice.
#[test]
fn a_reactant_that_becomes_bent_has_no_step_in_its_rate() {
    for (name, slope) in [
        ("bent", -3e-3),
        ("hardly-bent", -1e-5),
        ("hardly-straight", 1e-5),
        ("straight-again", 3e-3),
    ] {
        let model = normal([slope, 0.1], [0.02, 0.083]);
        let expected = model.classical_rate(1000.0);
        let row = model.row(name);
        let off = (number(&row, "rate_per_s") / expected).ln();
        assert!(off.abs() < 0.03, "{name}: {off} {row:#}");
    }
}

/// The bend of the crossing is flat between a reactant and a product with opposite slopes.
#[test]
fn a_crossing_with_a_flat_bend_has_the_classical_rate() {
    for (name, share) in [("flat-crossing", 0.0), ("soft-crossing", 1.0)] {
        // By the slopes along the bonds the crossing has 4/9 of the bend of the reactant and 5/9 of
        // that of the product.
        let slope = 0.01;
        let model = normal([slope, 0.05], [-0.8 * slope + 0.0032 * share, 0.12]);
        let expected = model.classical_rate(1000.0);
        let row = model.row(name);
        let off = (number(&row, "rate_per_s") / expected).ln();
        assert!(off.abs() < 0.03, "{name}: {off} {row:#}");
        assert!(row["channels"][0]["near_line"]["crossing"].is_object());
    }
}

/// Both structures are bent and close to a line. The row says that the bends can make the rate wrong.
#[test]
fn an_inverted_rate_close_to_a_line_has_its_bends_in_the_error() {
    let model = inverted(1.6, -0.97, -0.93, [[0.0, 0.3], [1.6 * 0.3 * 0.04, 0.25]]);
    let expected = model.classical_rate(1000.0);
    let row = model.row("near");
    assert_eq!(row["status"], "approximate", "{row:#}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("almost straight"), "{warning}");
    let off = (number(&row, "rate_per_s") / expected).ln().abs();
    assert!(off < number(&row, "ln_rate_error"), "{off}: {row:#}");
    let off = (number(&row, "classical_rate_per_s") / expected).ln().abs();
    assert!(off < 0.1, "{off}: {row:#}");
}

/// With the whole rotation the turn about the long axis is in the rotor. The lowest levels come from
/// vibrations and would have it once more.
#[test]
fn the_turn_about_the_axis_counts_once_at_a_fixed_energy() {
    let minimum = [2.1, 2.3, BENT];
    let crossing = [2.25, 2.32, -1.0];
    let reactant = State {
        energy: 0.0,
        at: minimum,
        slope: [0.0; 3],
        curvature: [0.45, 0.5, 0.1],
    };
    let product = State {
        energy: reactant.energy(crossing),
        at: crossing,
        slope: [-0.06, -0.02, 0.06],
        curvature: [0.4, 0.45, 0.08],
    };
    let model = Model {
        masses: MASSES,
        states: [reactant, product],
        minimum,
        crossing,
    };
    let row = &model.report("once", "energies_kcal_mol = [25.0]", true)["results"][0];
    let expected = model.classical_number(25.0 * KCAL);
    let off = (number(row, "cumulative_probability") / expected)
        .ln()
        .abs();
    assert!(off < 0.1, "{off}: {row:#}");
    assert!(row["without_lowest_levels"].is_null(), "{row:#}");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("no vibration with separate levels"),
        "{warning}"
    );
}
