use super::super::crossover;
use super::super::rate_constant::tests::empty_report;
use super::super::{run_generic, WorkflowCommand};
use super::*;
use crate::pes::PesDeriv;
use crate::spectral::PI;
use crate::AMU;

#[derive(Clone, Copy, PartialEq)]
enum Path {
    /// Three equal atoms in a triangle with two springs as sides and [`bent`] along
    /// the third one.
    Triangle,
    /// One atom on a straight path with two barriers.
    Line,
    /// The same without a potential before this place.
    Torn(f64),
    /// The same with a slope before this place that goes down without an end.
    Endless(f64),
    /// One atom on a circle with two barriers, so both lead between the same wells.
    Ring,
}

/// `height/cosh²((x − at)/width)` and its slope.
fn hump([height, at, width]: [f64; 3], x: f64) -> [f64; 2] {
    let u = (x - at) / width;
    let part = height / u.cosh().powi(2);
    [part, -2.0 * part * u.tanh() / width]
}

/// The barrier at 7.5 and the further hill at 4.3 bohr between a wall on each side.
fn bent(r: f64) -> [f64; 2] {
    let [a, da] = hump([0.02, 7.5, 0.9], r);
    let [b, db] = hump([0.0195, 4.3, 1.0], r);
    let u = (r - 6.0) / 4.2;
    [a + b + 0.05 * u.powi(10), da + db + 0.5 * u.powi(9) / 4.2]
}

const BOND: f64 = 6.0;
/// Radius of the circle.
const RING: f64 = 4.0;

impl Path {
    fn gradient(&self, x: &[f64]) -> (f64, Vec<f64>) {
        if *self == Path::Ring {
            let (r, angle) = (x[0].hypot(x[1]), x[1].atan2(x[0]));
            let [a, da] = hump([0.02, 0.0, 1.0 / RING], angle);
            let [b, db] = hump([0.016, PI, 2.2 / RING], angle);
            let [c, dc] = hump([0.016, -PI, 2.2 / RING], angle);
            let slope = (da + db + dc) / r;
            let energy = a + b + c + 0.025 * ((r - RING).powi(2) + x[2] * x[2]);
            let out = 0.05 * (r - RING);
            let [ex, ey] = [x[0] / r, x[1] / r];
            let gradient = vec![out * ex - slope * ey, out * ey + slope * ex, 0.05 * x[2]];
            return (energy, gradient);
        }
        if *self != Path::Triangle {
            if matches!(self, Path::Torn(from) if x[0] < *from) {
                return (f64::NAN, vec![f64::NAN; 3]);
            }
            let [a, da] = hump([0.02, 0.0, 1.0], x[0]);
            let [b, db] = hump([0.016, 7.0, 2.2], x[0]);
            let across = 0.5 * 0.05 * (x[1] * x[1] + x[2] * x[2]);
            let far = match self {
                Path::Endless(from) => (from - x[0]).max(0.0),
                _ => 0.0,
            };
            let down = 0.002 * far * far / (1.0 + far);
            let slope = 0.002 * far * (2.0 + far) / (1.0 + far).powi(2);
            return (
                a + b + across - down,
                vec![da + db + slope, 0.05 * x[1], 0.05 * x[2]],
            );
        }
        let (mut energy, mut gradient) = (0.0, vec![0.0; 9]);
        for (i, j, ends) in [(0, 1, false), (1, 2, false), (0, 2, true)] {
            let apart: Vec<f64> = (0..3).map(|k| x[3 * i + k] - x[3 * j + k]).collect();
            let r = apart.iter().map(|x| x * x).sum::<f64>().sqrt();
            let [value, slope] = if ends {
                bent(r)
            } else {
                [0.15 * (r - BOND).powi(2), 0.3 * (r - BOND)]
            };
            energy += value;
            for k in 0..3 {
                gradient[3 * i + k] += slope * apart[k] / r;
                gradient[3 * j + k] -= slope * apart[k] / r;
            }
        }
        (energy, gradient)
    }
}

impl Pes for Path {
    fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, _: u8) -> PesDeriv {
        let (energy, gradients): (Vec<_>, Vec<_>) =
            xs.chunks(n_dof).map(|x| self.gradient(x)).unzip();
        PesDeriv {
            energy,
            gradient: Some(gradients.concat()),
            hessian: None,
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let step = 1.0e-4 / v.iter().map(|v| v * v).sum::<f64>().sqrt();
        let at = |factor: f64| {
            let moved: Vec<f64> = (x.iter().zip(v))
                .map(|(x, v)| x + factor * step * v)
                .collect();
            self.gradient(&moved).1
        };
        let [near, back, far, far_back] = [1.0, -1.0, 2.0, -2.0].map(at);
        Ok((0..x.len())
            .map(|i| (8.0 * (near[i] - back[i]) - (far[i] - far_back[i])) / (12.0 * step))
            .collect())
    }
}

/// Three atoms with this distance of the outer ones, in bohr.
fn triangle(r: f64) -> [f64; 9] {
    let high = (BOND * BOND - 0.25 * r * r).sqrt();
    [-0.5 * r, 0.0, 0.0, 0.0, high, 0.0, 0.5 * r, 0.0, 0.0]
}

fn run(path: Path, keys: &str, constants: &str, temperatures: &str) -> WorkflowReport {
    let (mut pes, molecule) = (path, path == Path::Triangle);
    let config: WorkflowConfig = toml::from_str(&format!(
        r#"
        temperatures = {temperatures}
        {keys}
        [system]
        name = "two barriers"
        geometry = "s.xyz"
        molecule = {molecule}
        [pes]
        kind = "rgpot"
        engine = "engine.so"
        config = "engine.capnp"
        {constants}
        "#
    ))
    .expect("test configuration");
    let x = if molecule {
        // Where the slope of the further hill and of the wall is zero too.
        let (mut low, mut high) = (7.2, 7.8);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if bent(middle)[1] > 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        triangle(low).to_vec()
    } else {
        vec![if path == Path::Ring { RING } else { 0.0 }, 0.0, 0.0]
    };
    let atoms = x.len() / 3;
    let geometry = Geometry {
        symbols: vec!["C".to_string(); atoms],
        coordinates_bohr: x.clone(),
        masses_au: vec![if molecule { 12.0 } else { 20.0 } * AMU; x.len()],
        cell_angstrom: [0.0; 9],
        periodic_axes: [false; 3],
        fixed: vec![false; x.len()],
    };
    let energy = pes.gradient(&x).0;
    let mut report = empty_report(&config);
    let command = WorkflowCommand::Rate;
    run_generic(&config, command, &geometry, energy, &mut pes, &mut report);
    report
}

fn chosen(row: &RateRecord) -> (Formula, f64, f64) {
    let best = row.recommended.as_ref().expect("a rate");
    (best.formula, best.ln_kappa, best.bar.expect("a bar"))
}

#[test]
fn a_further_hill_takes_its_loss_off_unless_the_well_is_an_end() {
    let runs = ["", "well_is_end = true", "well_is_end = false"]
        .map(|key| run(Path::Line, key, "", "[45.0, 24.0]"));
    let [open, end, asked] = &runs;
    let (over, into) = (&open.results[1], &end.results[1]);
    let hill = over.further_hill.as_ref().expect("a further hill");
    let (formula, rate, bar) = chosen(into);
    assert_eq!(formula, hill.into_well.formula);
    assert!(hill.loss > 1.0, "{}", hill.loss);
    assert_eq!(
        chosen(over),
        (
            Formula::OverFurtherHill,
            rate - hill.loss,
            hill.over_further_hill.bar.unwrap()
        )
    );
    assert!(hill.over_further_hill.bar.unwrap() > bar);
    assert!(hill.hills[0].action > hill.hills[0].barrier_action);
    assert_eq!(chosen(&asked.results[1]), chosen(over));
    assert!(hill.note.contains(KEY), "{}", hill.note);

    let kept = into.further_hill.as_ref().expect("a further hill");
    assert_eq!((kept.recommended, kept.loss), ("into-well", hill.loss));
    assert!(kept.is_into_well() && into_well(into).is_none());
    assert_eq!(chosen(&into_well(over).unwrap()), (formula, rate, bar));
    let numerical = |row| crossover::best(row).expect("a rate").numerical;
    assert_eq!(numerical(over), numerical(into));

    let cells = cells(over);
    assert_eq!(cells[0], "over-further-hill");
    assert_eq!(cells[5], hill.note);
    // The hill is lower than the barrier and does little where it is warm.
    let warm = open.results[0].further_hill.as_ref();
    assert!(warm.is_none_or(|hill| hill.loss < 0.2), "{warm:?}");
}

#[test]
fn a_temperature_without_a_loss_leaves_the_others_theirs() {
    // Above the barrier, and at 24 K above all energies that count.
    let level = "reactant_level_hartree = 0.0225";
    let report = run(Path::Line, level, "", "[45.0, 24.0]");
    let crossover = report.crossover.expect("a crossover");
    let search = crossover.further_hill.expect("a search");
    let refusal = search.refusal.expect("a refusal");
    assert!(refusal.starts_with("24 K: "), "{refusal}");
    assert_eq!(search.ends, [Some("flat"); 2]);
}

#[test]
fn the_well_that_holds_the_given_reactant_is_an_end() {
    let directory =
        std::env::temp_dir().join(format!("spectral-instanton-hill-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let given = |name: &str, r: f64| {
        let rows: String = (triangle(r).chunks(3))
            .map(|x| {
                x.iter()
                    .map(|x| format!(" {}", x / ANGSTROM_TO_BOHR))
                    .collect::<String>()
            })
            .map(|x| format!("C{x}\n"))
            .collect();
        let path = directory.join(name);
        std::fs::write(&path, format!("3\n\n{rows}")).unwrap();
        format!(
            "[rate_constant]\nsaddle_symmetry_number = 2\n[[rate_constant.reactants]]\n\
             name = \"well\"\natoms = [0, 1, 2]\nsymmetry_number = 2\ngeometry = {path:?}\n"
        )
    };
    let runs = [
        run(Path::Triangle, "", &given("well.xyz", 5.9), "[60.0]"),
        run(Path::Triangle, "", &given("other.xyz", 2.4), "[60.0]"),
        run(Path::Triangle, "", "", "[60.0]"),
    ];
    std::fs::remove_dir_all(directory).unwrap();
    let [reactant, other, none] = runs.each_ref().map(|report| &report.results[0]);
    let hill = |row: &RateRecord| row.further_hill.clone().expect("a further hill");
    let kept = hill(reactant);
    assert!(kept.is_into_well() && kept.loss > 0.1, "{kept:?}");
    assert!(kept.note.contains("holds the reactant"), "{}", kept.note);
    let (formula, rate, bar) = chosen(reactant);
    assert_eq!(formula, kept.into_well.formula);
    assert_eq!(
        (rate, Some(bar)),
        (kept.into_well.ln_kappa, kept.into_well.bar)
    );
    for (row, why) in [(other, "another minimum"), (none, "no reactant")] {
        let hill = hill(row);
        assert_eq!(chosen(row).0, Formula::OverFurtherHill);
        assert!(hill.note.contains(why), "{}", hill.note);
        assert!((rate - hill.loss - chosen(row).1).abs() < 1.0e-6);
    }
}

#[test]
fn a_hill_that_leads_back_to_the_start_takes_nothing_off() {
    let report = run(Path::Ring, "", "", "[24.0]");
    let end = run(Path::Ring, "well_is_end = true", "", "[24.0]");
    let row = &report.results[0];
    assert_eq!(row.status, "ok", "{:?}", row.refusal);
    assert!(row.further_hill.is_none(), "{:?}", row.further_hill);
    assert_eq!(chosen(row), chosen(&end.results[0]));
    let search = report.crossover.expect("a crossover").further_hill;
    assert_eq!(search.expect("a search").ends, [Some("start"); 2]);
    // The hill is there, and the key counts it.
    let asked = run(Path::Ring, "well_is_end = false", "", "[24.0]");
    let hill = asked.results[0].further_hill.as_ref();
    assert!(hill.expect("a further hill").loss > 1.0);
}

#[test]
fn a_hill_without_a_known_start_leaves_the_row_undecided() {
    for path in [Path::Torn(-2.5), Path::Endless(-2.5)] {
        check_undecided(path);
    }
}

fn check_undecided(torn: Path) {
    let report = run(torn, "", "", "[24.0]");
    let row = &report.results[0];
    let hill = row.further_hill.as_ref().expect("a further hill");
    assert_eq!(row.status, UNDECIDED, "{}", hill.note);
    let best = row.recommended.as_ref().expect("a rate");
    assert_eq!((best.formula, best.bar), (Formula::OverFurtherHill, None));
    assert_eq!(hill.over_further_hill.bar, None);
    assert!(hill.into_well.bar.is_some());
    assert!(
        hill.note.contains("was not followed to its end"),
        "{}",
        hill.note
    );
    let warning = row.warning.as_ref().expect("a warning");
    assert!(warning.ends_with(&hill.note), "{warning}");
    for (key, over) in [("well_is_end = true", false), ("well_is_end = false", true)] {
        let report = run(torn, key, "", "[24.0]");
        let row = &report.results[0];
        assert_eq!(row.status, "ok");
        assert_eq!(chosen(row).0 == Formula::OverFurtherHill, over);
    }
}
