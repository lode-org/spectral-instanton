//! `golden-rule` for molecules in files whose crossing point is close to its image by a swap of equal
//! atoms, or overlaps with it.

use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};

const WAVENUMBER: f64 = 219_474.631_363_2;
const DALTON: f64 = 1_822.888_486_209;
const BOLTZMANN: f64 = 3.166_811_563e-6;
const COUPLING: f64 = 1e-4;

type Energy<'a> = &'a dyn Fn(&[f64]) -> f64;

/// Slope by differences of the fourth order.
fn slope(energy: Energy, x: &[f64]) -> Vec<f64> {
    let h = 4e-3;
    (0..x.len())
        .map(|k| {
            let at = |steps: f64| {
                let mut moved = x.to_vec();
                moved[k] += steps * h;
                energy(&moved)
            };
            (8.0 * (at(1.0) - at(-1.0)) - (at(2.0) - at(-2.0))) / (12.0 * h)
        })
        .collect()
}

fn file(elements: &[&str], energy: Energy, x: &[f64]) -> Value {
    let (h, n) = (4e-3, x.len());
    let mut hessian = vec![0.0; n * n];
    for k in 0..n {
        for (steps, part) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
            let mut moved = x.to_vec();
            moved[k] += steps * h;
            for (i, own) in slope(energy, &moved).into_iter().enumerate() {
                let own = own * part / (12.0 * h);
                hessian[n * k + i] += 0.5 * own;
                hessian[n * i + k] += 0.5 * own;
            }
        }
    }
    json!({
        "elements": elements,
        "coordinates_bohr": x,
        "energy_hartree": energy(x),
        "gradient_hartree_bohr": slope(energy, x),
        "hessian_hartree_bohr2": hessian,
    })
}

/// The row at one temperature of the molecule with these states.
fn row(
    name: &str,
    elements: &[&str],
    masses: &[f64],
    states: [Energy; 2],
    [minimum, crossing]: [&[f64]; 2],
    temperature: f64,
) -> Value {
    let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("close-crossings-{name}"));
    std::fs::create_dir_all(&place).expect("create the directory");
    for (state, energy, x) in [
        ("minimum", states[0], minimum),
        ("reactant", states[0], crossing),
        ("product", states[1], crossing),
    ] {
        let text = file(elements, energy, x).to_string();
        std::fs::write(place.join(format!("{state}.json")), text).expect("write the file");
    }
    let config = format!(
        r#"
            schema_version = 1
            temperatures = [{temperature:?}]
            [system]
            name = "{name}"
            [model]
            kind = "molecule"
            masses_amu = {masses:?}
            coupling_cm1 = {coupling}
            [model.surfaces]
            kind = "quadratic"
            minimum = "minimum.json"
            reactant = "reactant.json"
            product = "product.json"
        "#,
        coupling = COUPLING * WAVENUMBER,
    );
    std::fs::write(place.join("config.toml"), config).expect("write the configuration");
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .args(["golden-rule", "config.toml", "--format", "json"])
        .current_dir(&place)
        .output()
        .expect("run the command");
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{name}: {errors}");
    let report: Value = serde_json::from_slice(&output.stdout).expect("JSON");
    report["results"][0].clone()
}

fn number(row: &Value, key: &str) -> f64 {
    row[key].as_f64().unwrap_or_else(|| panic!("{key}: {row}"))
}

/// Cosine of the angle O-Hg-O at both structures.
const COSINE: f64 = -0.2;
const OXYGEN: f64 = 16.0 * DALTON;
const MERCURY: f64 = 200.6 * DALTON;

/// O-Hg-O with a harmonic reactant. Its antisymmetric stretch `q`, its symmetric one and its bend do
/// not mix, and the two states differ in the first two.
struct Oxide {
    /// Vibrations of the two stretches in cm-1.
    vibrations: [f64; 2],
    temperature: f64,
    /// The crossing point: distance from its image in widths of the vibration of `q`, and the
    /// energy of the other stretch there in `k_B T`.
    widths: f64,
    other: f64,
    /// Slope of the product there over that of the reactant, with the other sign.
    steepness: f64,
}

impl Oxide {
    /// Mass-weighted `q` at the crossing point.
    fn crossing(&self) -> f64 {
        let frequency = self.vibrations[0] / WAVENUMBER;
        let thermal = (0.5 * frequency / (BOLTZMANN * self.temperature)).tanh();
        0.5 * self.widths * (0.5 / (frequency * thermal)).sqrt()
    }

    /// `is_pair` has a product that falls to both sides of `q = 0`. The other one has its lowest
    /// crossing at `q = 0`, and `off` is how far in bohr an optimization stopped before it.
    fn row(&self, name: &str, is_pair: bool, off: f64) -> Value {
        let mass = |side: f64| 1.0 / (1.0 / OXYGEN + (1.0 + side * COSINE) / MERCURY);
        let [first, second] = [mass(-1.0), mass(1.0)];
        let spring = second * (self.vibrations[1] / WAVENUMBER).powi(2);
        let stiff = (self.vibrations[0] / WAVENUMBER).powi(2);
        let bend = {
            let turn = (1.0 / OXYGEN + 1.0 / MERCURY) * 2.0 / (3.6 * 3.6);
            let turn = (1.0 - COSINE * COSINE) * turn
                - 2.0 * COSINE * (1.0 - COSINE * COSINE) / (MERCURY * 3.6 * 3.6);
            (450.0 / WAVENUMBER).powi(2) / turn
        };
        let coordinates = |x: &[f64]| {
            let side = |atom: usize| [0, 1, 2].map(|axis| x[3 * atom + axis] - x[3 + axis]);
            let (one, two) = (side(0), side(2));
            let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let [a, b] = [dot(one, one).sqrt(), dot(two, two).sqrt()];
            let half = 0.5_f64.sqrt();
            let sum = (a + b) * half - 3.6 * 2.0_f64.sqrt();
            (
                (a - b) * half * first.sqrt(),
                sum,
                dot(one, two) / (a * b) - COSINE,
            )
        };
        let at = |q: f64, sum: f64| {
            let (q, half) = (q / first.sqrt(), 0.5_f64.sqrt());
            let sum = sum + 3.6 * 2.0_f64.sqrt();
            let [a, b] = [(sum + q) * half, (sum - q) * half];
            let sine = (1.0 - COSINE * COSINE).sqrt();
            vec![a * sine, 0.0, a * COSINE, 0.0, 0.0, 0.0, 0.0, 0.0, b]
        };
        let r = self.steepness;
        let q0 = if is_pair { self.crossing() } else { 0.0 };
        let s0 = (2.0 * self.other * BOLTZMANN * self.temperature / spring).sqrt();
        let height = 0.5 * stiff * q0 * q0 + 0.5 * spring * s0 * s0;
        let reactant = |x: &[f64]| {
            let (q, s, z) = coordinates(x);
            0.5 * (stiff * q * q + spring * s * s + bend * z * z)
        };
        let product = |x: &[f64]| {
            let (q, s, z) = coordinates(x);
            let along = if is_pair {
                -r * stiff * q0 * (q - q0)
            } else {
                // At 0.05 bohr this is a tenth more than the harmonic part.
                let far = q * q / (first * 0.05 * 0.05);
                0.5 * stiff * q * q * (1.0 + 0.1 * far)
            };
            let far = s - s0 - r * s0;
            height + along + 0.5 * spring * (far * far - r * r * s0 * s0) + 0.5 * bend * z * z
        };
        let place = at(q0 + off * first.sqrt(), s0);
        row(
            name,
            &["O", "Hg", "O"],
            &[16.0, 200.6, 16.0],
            [&reactant, &product],
            [&at(0.0, 0.0), &place],
            self.temperature,
        )
    }
}

/// Exact rates: all levels of the two stretches, and the states of the product at their energies for
/// both sides together, so that the two ways interfere.
#[test]
fn two_close_crossings_count_twice() {
    for (name, oxide, exact, status) in [
        (
            "four-widths",
            Oxide {
                vibrations: [1000.0, 700.0],
                temperature: 300.0,
                widths: 4.0,
                other: 0.0,
                steepness: 2.0,
            },
            23.573,
            "ok",
        ),
        (
            "two-widths",
            Oxide {
                vibrations: [1400.0, 700.0],
                temperature: 300.0,
                widths: 2.3,
                other: 3.0,
                steepness: 1.5,
            },
            23.863,
            "ok",
        ),
        (
            "one-width",
            Oxide {
                vibrations: [1000.0, 600.0],
                temperature: 500.0,
                widths: 1.0,
                other: 3.0,
                steepness: 1.5,
            },
            23.338,
            "approximate",
        ),
    ] {
        let row = oxide.row(name, true, 0.0);
        assert_eq!(row["channels"][0]["equivalent_crossings"], 2, "{row}");
        assert_eq!(row["status"], status, "{row}");
        let off = (number(&row, "ln_rate") - exact).abs();
        assert!(off < number(&row, "ln_rate_error"), "{exact}: {row}");
        let warning = row["warning"].as_str().expect("a warning");
        assert!(warning.contains("counts as another one"), "{warning}");
    }
}

/// A soft stretch reaches an image that is 0.22 bohr away, and both ways interfere. The exact rate
/// is 1.2 times that of one crossing and not 2 times.
#[test]
fn an_overlap_with_a_far_image_is_in_the_error() {
    let [near, apart] = [("overlap", 2.4), ("no-overlap", 5.5)].map(|(name, widths)| {
        let oxide = Oxide {
            vibrations: [200.0, 600.0],
            temperature: 200.0,
            widths,
            other: 3.0,
            steepness: 1.5,
        };
        let row = oxide.row(name, true, 0.0);
        assert_eq!(row["channels"][0]["equivalent_crossings"], 2, "{row}");
        assert_eq!(row["status"], "ok", "{row}");
        row
    });
    let off = (number(&near, "ln_rate") - 24.258).abs();
    let error = number(&near, "ln_rate_error");
    assert!(off < error && error < off + 0.2, "{near}");
    let warning = near["warning"].as_str().expect("a warning");
    assert!(
        warning.contains("0.22 bohr away") && warning.contains("They overlap"),
        "{warning}"
    );
    let warning = apart["warning"].as_str().unwrap_or_default();
    assert!(!warning.contains("an image of the"), "{warning}");
}

/// The same distance from the image is what an optimization leaves that stopped early. The files say
/// where the harmonic surfaces have their lowest crossing, which is beside the symmetric one.
#[test]
fn a_loose_symmetric_crossing_counts_once() {
    let oxide = Oxide {
        vibrations: [1000.0, 700.0],
        temperature: 300.0,
        widths: 0.0,
        other: 5.0,
        steepness: 1.0,
    };
    let [tight, loose] = [("tight", 0.0), ("loose", 0.05)].map(|(name, off)| {
        let row = oxide.row(name, false, off);
        assert_eq!(row["channels"][0]["equivalent_crossings"], 1, "{row}");
        let warning = row["warning"].as_str().unwrap_or_default();
        assert!(!warning.contains("an image of the"), "{warning}");
        number(&row, "ln_rate")
    });
    // The Hessians beside the crossing point are other ones. A second crossing would be 0.69 more.
    assert!((loose - tight).abs() < 0.5, "{tight} {loose}");
}

/// F-O-O-F is twisted at its minimum and flat at its crossing point, so the two hands of the minimum
/// share it. One bond is longer there, so the turn that swaps the ends of the minimum leads to
/// another crossing point close by, which both hands share too. With names that forbid the swap one
/// crossing is left.
#[test]
fn close_crossings_that_two_wells_share_count_once_for_each_well() {
    let vector = |x: &[f64], from: usize| [0, 1, 2].map(|k| x[3 * from + 3 + k] - x[3 * from + k]);
    let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let coordinates = |x: &[f64]| {
        let [a, b, c] = [0, 1, 2].map(|from| vector(x, from));
        let lengths = [a, b, c].map(|own| dot(own, own).sqrt());
        let across = |own: [f64; 3]| {
            let along = dot(own, b) / dot(b, b);
            [0, 1, 2].map(|k| own[k] - along * b[k])
        };
        let (one, two) = (across(a), across(c));
        let turn = -dot(one, two) / (dot(one, one) * dot(two, two)).sqrt();
        let bends = [(a, 0), (c, 2)].map(|(own, k)| dot(own, b) / (lengths[k] * lengths[1]) - 0.2);
        (lengths, bends, turn)
    };
    let chain = |[first, last]: [f64; 2], degrees: f64| {
        let sine = (1.0_f64 - 0.04).sqrt();
        let (sin, cos) = degrees.to_radians().sin_cos();
        let end = [2.8 + 0.2 * last, -sine * cos * last, sine * sin * last];
        [
            &[
                -0.2 * first,
                -sine * first,
                0.0,
                0.0,
                0.0,
                0.0,
                2.8,
                0.0,
                0.0,
            ][..],
            &end,
        ]
        .concat()
    };
    let (stiff, far, top) = (0.5, 0.06, 0.003);
    let common = |lengths: [f64; 3], bends: [f64; 2]| {
        let bend = bends.iter().map(|own| own * own).sum::<f64>();
        0.5 * 0.3 * (lengths[1] - 2.8).powi(2) + 0.5 * 0.15 * bend
    };
    // The flat one with both ends on one side has `turn = 1`, and the minimum has `turn = 0`.
    let reactant = |x: &[f64]| {
        let (lengths, bends, turn) = coordinates(x);
        let bonds = (lengths[0] - 1.8).powi(2) + (lengths[2] - 1.8).powi(2);
        0.5 * stiff * bonds + common(lengths, bends) + top * turn * turn
    };
    let crossing = chain([1.8 + far, 1.8 - far], 0.0);
    let height = reactant(&crossing);
    let (_, _, flat) = coordinates(&crossing);
    let product = |x: &[f64]| {
        let (lengths, bends, turn) = coordinates(x);
        let [first, last] = [lengths[0] - 1.8 - far, lengths[2] - 1.8 + far];
        height - stiff * far * (first - last)
            + 0.5 * stiff * (first + last).powi(2) / 2.0
            + common(lengths, bends)
            + 8.0 * top * (1.0 - turn * flat)
    };
    let minimum = chain([1.8, 1.8], 90.0);
    let rows = [("swap", "F"), ("no-swap", "Cl")].map(|(name, last)| {
        row(
            name,
            &["F", "O", "O", last],
            &[19.0, 16.0, 16.0, 19.0],
            [&reactant, &product],
            [&minimum, &crossing],
            500.0,
        )
    });
    let counts = rows.each_ref().map(|row| {
        let channel = &row["channels"][0];
        [
            &channel["equivalent_crossings"],
            &channel["wells_at_a_crossing"],
        ]
    });
    assert_eq!(counts, [[2, 2], [1, 2]], "{rows:?}");
    let [both, one] = rows.each_ref().map(|row| number(row, "ln_rate"));
    assert!((both - one - 2.0_f64.ln()).abs() < 1e-6, "{both} {one}");
}
