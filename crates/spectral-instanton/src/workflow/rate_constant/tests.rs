use super::super::{
    run_generic_monitored, OutputFormat, ProductError, RateRecord, ResonanceSummary,
    SurfaceSnapshot,
};
use super::*;

/// A surface of the distances of three or four atoms, with its Hessian
/// products from central differences of the exact gradient.
struct Distances {
    leps: bool,
    /// Energy between the first and the last atom at a distance of 1 bohr, for
    /// two charges the product of them.
    charges: f64,
    /// The same between the first atom and the second one.
    nearer: f64,
    /// Power of the inverse distance that they fall off with.
    power: i32,
}

impl Distances {
    /// Energy and its slope along each distance.
    fn value(&self, r: &[f64]) -> (f64, Vec<f64>) {
        let (energy, mut slopes) = self.neutral(r);
        let mut total = energy;
        for (pair, charges) in [(r.len().min(2) - 1, self.charges), (0, self.nearer)] {
            let tail = charges / r[pair].powi(self.power);
            slopes[pair] -= f64::from(self.power) * tail / r[pair];
            total += tail;
        }
        (total, slopes)
    }

    fn neutral(&self, r: &[f64]) -> (f64, Vec<f64>) {
        if !self.leps {
            let (depth, size) = (0.01, 3.0_f64);
            let mut energy = 0.0;
            let slopes = r
                .iter()
                .map(|r| {
                    let six = (size / r).powi(6);
                    energy += 4.0 * depth * (six * six - six);
                    -24.0 * depth * (2.0 * six * six - six) / r
                })
                .collect();
            return (energy, slopes);
        }
        let (depth, steep, r0, sato) = (0.1745, 1.03, 1.4, 0.14);
        let mut coulomb = [[0.0; 2]; 3];
        let mut exchange = [[0.0; 2]; 3];
        for (i, r) in r.iter().enumerate() {
            let e = (-steep * (r - r0)).exp();
            let slope = -steep * e;
            let singlet = [e * e - 2.0 * e, 2.0 * (e - 1.0) * slope]
                .map(|value| depth * value * (1.0 + sato));
            let triplet = [e * e + 2.0 * e, 2.0 * (e + 1.0) * slope]
                .map(|value| 0.5 * depth * value * (1.0 - sato));
            for order in 0..2 {
                coulomb[i][order] = 0.5 * (singlet[order] + triplet[order]);
                exchange[i][order] = 0.5 * (singlet[order] - triplet[order]);
            }
        }
        let [a, b, c] = exchange.map(|value| value[0]);
        let root = (0.5 * ((a - b).powi(2) + (b - c).powi(2) + (a - c).powi(2))).sqrt();
        let total: f64 = coulomb.iter().map(|value| value[0]).sum();
        let slopes = (0..3)
            .map(|i| {
                let others = a + b + c - exchange[i][0];
                let of_root = 0.5 * (2.0 * exchange[i][0] - others) / root * exchange[i][1];
                (coulomb[i][1] - of_root) / (1.0 + sato)
            })
            .collect();
        ((total - root) / (1.0 + sato), slopes)
    }

    fn gradient(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let atoms = x.len() / 3;
        let pairs: Vec<(usize, usize)> = (0..atoms)
            .flat_map(|i| (i + 1..atoms).map(move |j| (i, j)))
            .collect();
        let r: Vec<f64> = pairs
            .iter()
            .map(|(i, j)| {
                (0..3)
                    .map(|k| (x[3 * i + k] - x[3 * j + k]).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let (energy, slopes) = self.value(&r);
        let mut gradient = vec![0.0; x.len()];
        for ((i, j), (slope, r)) in pairs.iter().zip(slopes.iter().zip(&r)) {
            for k in 0..3 {
                let along = slope * (x[3 * i + k] - x[3 * j + k]) / r;
                gradient[3 * i + k] += along;
                gradient[3 * j + k] -= along;
            }
        }
        (energy, gradient)
    }
}

impl Pes for Distances {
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
        let step = 1.0e-4 / v.iter().map(|value| value * value).sum::<f64>().sqrt();
        let at = |factor: f64| {
            let moved: Vec<f64> = x
                .iter()
                .zip(v)
                .map(|(x, v)| x + factor * step * v)
                .collect();
            self.gradient(&moved).1
        };
        let [near, back, far, far_back] = [at(1.0), at(-1.0), at(2.0), at(-2.0)];
        Ok((0..x.len())
            .map(|i| (8.0 * (near[i] - back[i]) - (far[i] - far_back[i])) / (12.0 * step))
            .collect())
    }
}

/// From `scripts/rate_constant_mpmath.py`: `ln k` at 300 and 200 K.
const LEPS: [(f64, f64); 2] = [
    (300.0, -36.771_966_060_490_365),
    (200.0, -43.672_026_568_303_14),
];
const FOUR_ATOMS: [(f64, f64); 2] = [
    (300.0, 22.997_449_440_634_327),
    (200.0, 18.737_278_996_574_556),
];

fn leps_geometry() -> Geometry {
    let r = 1.753_465_606_301_226_9;
    Geometry {
        symbols: vec!["H".to_string(); 3],
        coordinates_bohr: vec![0.0, 0.0, 0.0, 0.0, 0.0, r, 0.0, 0.0, 2.0 * r],
        masses_au: vec![1.007_825_03 * AMU; 9],
        cell_angstrom: [0.0; 9],
        periodic_axes: [false; 3],
        fixed: vec![false; 9],
    }
}

fn leps_config(extra: &str, reactants: &str) -> WorkflowConfig {
    toml::from_str(&format!(
        r#"
        temperatures = [250.0, 200.0]
        [system]
        name = "H + H2"
        geometry = "h3.xyz"
        molecule = true
        [pes]
        kind = "rgpot"
        engine = "engine.so"
        config = "engine.capnp"
        [rate_constant]
        {extra}
        {reactants}
        "#
    ))
    .expect("test configuration")
}

const ATOM_AND_DIATOMIC: &str = r#"
        [[rate_constant.reactants]]
        name = "H"
        atoms = [0]
        electronic_degeneracy = 2
        [[rate_constant.reactants]]
        name = "H2"
        atoms = [1, 2]
        symmetry_number = 2
        electronic_degeneracy = 1
"#;
const SADDLE_NUMBERS: &str = "saddle_symmetry_number = 1\n saddle_electronic_degeneracy = 2";

/// 1e-4 of `kT` at 200 K.
const ACCURACY: f64 = 6.3e-8;

fn close(found: f64, reference: f64, bar: f64) {
    assert!(
        (found - reference).abs() <= 2.0e-8 + bar,
        "{found:.15}, reference {reference:.15}, bar {bar:.1e}"
    );
}

#[test]
fn an_atom_and_a_diatomic_give_the_reference_rate_constant() {
    let geometry = leps_geometry();
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let settings = config.rate_constant.as_ref().unwrap();
    settings.validate(&config, Some(&geometry)).unwrap();
    let mut pes = Distances {
        leps: true,
        charges: 0.0,
        nearer: 0.0,
        power: 1,
    };
    let energy = pes.gradient(&geometry.coordinates_bohr).0;
    let reaction = Reaction::solve(settings, &geometry, energy, ACCURACY, &mut pes).unwrap();
    for (temperature, reference) in LEPS {
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let kappa = |ln_kappa, bar| {
            Some(Estimate {
                ln_kappa,
                bar,
                numerical: Some(1.0e-3),
            })
        };
        let kappas = [kappa(1.5, Some(0.3)), kappa(2.0, None)];
        let k = reaction
            .rate_constants("cm3/s", beta, 0.0, kappas, Counted::default())
            .unwrap();
        let tst = k.harmonic_tst;
        close(tst.ln_value, reference, tst.numerical_bar.unwrap());
        assert_eq!((tst.bar, tst.lower, tst.upper), (None, None, None));
        let best = k.recommended.unwrap();
        assert_eq!(best.ln_value, tst.ln_value + 1.5);
        assert!((0.3..0.3001).contains(&best.bar.unwrap()));
        assert!(best.lower.unwrap() < best.value && best.value < best.upper.unwrap());
        let plain = k.plain_instanton.unwrap();
        assert_eq!(plain.ln_value, tst.ln_value + 2.0);
        assert_eq!((plain.bar, plain.lower, plain.upper), (None, None, None));
        for k in [best, plain] {
            assert!((1.0e-3..1.1e-3).contains(&k.numerical_bar.unwrap()));
        }
    }
    let summary = &reaction.summary;
    close(summary.barrier_hartree, 0.014_634_395_411_765_84, 0.0);
    assert!(summary.assumed.is_empty());
    assert!(summary.left_out.contains(&UNREPORTED_PRODUCTS.to_string()));
    assert_eq!(summary.reactants[1].frequencies_cm1.len(), 1);
    let zero_point = 0.5 * summary.reactants[1].frequencies_cm1[0] / 219_474.631_363_2;
    let level = energy - summary.barrier_hartree + zero_point;
    let found = reaction.lowest_level(energy);
    assert!((found.energy - level).abs() < 1.0e-9, "{found:?} {level}");
    assert!(found.bar >= reaction.interaction && found.bar < 1.0e-5);
}

/// The two reactants with a tail between them, in a cubic box of this width.
fn with_tail(charges: f64, power: i32, accuracy: f64, width: f64) -> Reaction {
    with_tails([charges, 0.0], power, accuracy, width)
}

fn with_tails([charges, nearer]: [f64; 2], power: i32, accuracy: f64, width: f64) -> Reaction {
    let mut geometry = leps_geometry();
    for axis in 0..3 {
        geometry.cell_angstrom[4 * axis] = width;
    }
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let settings = config.rate_constant.as_ref().unwrap();
    let mut pes = Distances {
        leps: true,
        charges,
        nearer,
        power,
    };
    let energy = pes.gradient(&geometry.coordinates_bohr).0;
    let mut reaction =
        Reaction::solve(settings, &geometry, energy, accuracy, &mut pes).expect("two reactants");
    // The tails raise the saddle by this much, and nothing at infinity.
    for (charges, z) in [(charges, 8), (nearer, 5)] {
        reaction.summary.barrier_hartree -= charges / geometry.coordinates_bohr[z].powi(power);
    }
    reaction
}

/// Error of the barrier.
fn error(reaction: &Reaction) -> f64 {
    let neutral = with_tail(0.0, 1, ACCURACY, 0.0).summary.barrier_hartree;
    (reaction.summary.barrier_hartree - neutral).abs()
}

/// An accuracy that no energy between two reactants misses.
const NO_MATTER: f64 = f64::INFINITY;

#[test]
fn the_energy_between_two_charged_reactants_is_taken_away() {
    for charges in [0.03, 0.01, 0.001, -0.001, -0.01] {
        let left = with_tail(charges, 1, NO_MATTER, 0.0);
        let (found, bar) = (error(&left), left.interaction);
        assert!(
            found <= bar && bar < 1.1 * found,
            "{charges}: error {found:.3e}, bar {bar:.3e}"
        );
        assert_eq!(left.summary.extrapolated_hartree, None);

        let gone = with_tail(charges, 1, ACCURACY, 0.0);
        let (small, tight) = (error(&gone), gone.interaction);
        assert!(
            small <= tight && tight < 0.1 * bar,
            "{charges}: error {small:.3e}, bar {tight:.3e}, before {bar:.3e}"
        );
        assert_eq!(gone.summary.forces, left.summary.forces + 1);
        let taken = gone.summary.extrapolated_hartree.expect("a charged pair");
        assert!((taken.abs() - found).abs() <= small + 1.0e-15);
        assert!(taken * charges > 0.0);
    }
}

#[test]
fn charges_of_both_signs_in_one_molecule_stay_within_the_bar() {
    // An ion like OH⁻, with its centre of charge outside of the molecule.
    for total in [0.01, -0.01] {
        let charges = [1.8 * total, -0.8 * total];
        for accuracy in [NO_MATTER, ACCURACY] {
            let reaction = with_tails(charges, 1, accuracy, 0.0);
            let (found, bar) = (error(&reaction), reaction.interaction);
            assert!(
                found <= bar,
                "{total}, {accuracy:.1e}: error {found:.4e}, bar {bar:.4e}"
            );
        }
    }
}

#[test]
fn the_bar_holds_what_a_charge_does_to_the_vibration_and_the_rotation_of_the_other() {
    let beta = 1.0 / (KB_DEFAULT * 200.0);
    let partition = |reaction: &Reaction| {
        let body = &reaction.reactants[1];
        let vibration = spectral::log_two_sinh(0.5 * beta * body.curvatures[0].sqrt()).unwrap();
        body.log_rotation(beta).unwrap() - vibration
    };
    let neutral = partition(&with_tail(0.0, 1, ACCURACY, 0.0));
    for charges in [[0.03, 0.0], [-0.01, 0.0], [0.018, -0.008], [-0.018, 0.008]] {
        let reaction = with_tails(charges, 1, ACCURACY, 0.0);
        let change = (partition(&reaction) - neutral).abs();
        let bar = reaction.reactants[1].stretch_bar(beta, reaction.moved[1]);
        assert!(
            change <= bar && bar < 5.0 * change,
            "{charges:?}: change {change:.3e}, bar {bar:.3e}"
        );
        assert_eq!(reaction.moved[0], 0.0);
    }
}

#[test]
fn reactants_without_a_charge_each_keep_their_barrier_and_their_calls() {
    // Nothing, an ion with a dipole, two dipoles, and an ion with a molecule
    // that it polarises.
    for (charges, power) in [
        (0.0, 1),
        (0.1, 2),
        (-0.1, 2),
        (0.2, 3),
        (-0.3, 4),
        (-1.0, 4),
    ] {
        let before = with_tail(charges, power, NO_MATTER, 0.0);
        let after = with_tail(charges, power, ACCURACY, 0.0);
        assert!(power == 1 || before.interaction > ACCURACY);
        assert!(error(&after) <= after.interaction + 1.0e-15);
        assert_eq!(after.interaction, before.interaction, "{charges}/r^{power}");
        assert_eq!(after.summary.forces, before.summary.forces);
        assert_eq!(after.summary.extrapolated_hartree, None);
        assert_eq!(
            after.summary.barrier_hartree,
            before.summary.barrier_hartree
        );
    }
}

#[test]
fn a_box_without_room_for_the_farthest_point_keeps_the_large_bar() {
    let free = with_tail(0.01, 1, ACCURACY, 0.0);
    // The reactants are 20.5 angstrom apart. Three times that are needed to
    // go on at all, and five times to extrapolate.
    for (width, extrapolated) in [(70.0, false), (101.0, false), (104.0, true)] {
        let boxed = with_tail(0.01, 1, ACCURACY, width);
        assert_eq!(
            boxed.summary.extrapolated_hartree.is_some(),
            extrapolated,
            "{width}"
        );
        assert!(error(&boxed) <= boxed.interaction);
        assert!(extrapolated == (boxed.interaction == free.interaction));
    }
}

/// Seen only far apart: another electronic state, or a poor convergence.
#[test]
fn a_jump_at_the_farthest_point_keeps_the_large_bar() {
    struct Jump(Distances);
    impl Pes for Jump {
        fn evaluate(&mut self, xs: &[f64], beads: usize, n_dof: usize, order: u8) -> PesDeriv {
            let mut found = self.0.evaluate(xs, beads, n_dof, order);
            for (energy, x) in found.energy.iter_mut().zip(xs.chunks(n_dof)) {
                if (x[5] - x[2]).abs() > 120.0 {
                    *energy += 0.01;
                }
            }
            found
        }
        fn has_directional_second_derivative(&self) -> bool {
            false
        }
        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.0.product(x, v)
        }
    }
    let geometry = leps_geometry();
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let mut pes = Jump(Distances {
        leps: true,
        charges: 0.01,
        nearer: 0.0,
        power: 1,
    });
    let energy = pes.0.gradient(&geometry.coordinates_bohr).0;
    let settings = config.rate_constant.as_ref().unwrap();
    let reaction = Reaction::solve(settings, &geometry, energy, ACCURACY, &mut pes).unwrap();
    let before = with_tail(0.01, 1, NO_MATTER, 0.0);
    assert_eq!(reaction.summary.extrapolated_hartree, None);
    assert_eq!(reaction.interaction, before.interaction);
    assert_eq!(reaction.summary.forces, before.summary.forces + 1);
}

/// A library can have exact products without a third and a fourth derivative.
#[test]
fn exact_products_without_higher_derivatives_give_the_same_reactants() {
    struct Products(Distances);
    impl Pes for Products {
        fn evaluate(&mut self, xs: &[f64], beads: usize, n_dof: usize, order: u8) -> PesDeriv {
            self.0.evaluate(xs, beads, n_dof, order)
        }
        fn has_directional_second_derivative(&self) -> bool {
            true
        }
        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct {
                value: self.0.product(x, v)?,
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 1.0,
            })
        }
        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.0.product(x, v)
        }
    }
    let geometry = leps_geometry();
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let mut pes = Products(Distances {
        leps: true,
        charges: 0.0,
        nearer: 0.0,
        power: 1,
    });
    let energy = pes.0.gradient(&geometry.coordinates_bohr).0;
    let settings = config.rate_constant.as_ref().unwrap();
    let reaction = Reaction::solve(settings, &geometry, energy, ACCURACY, &mut pes).unwrap();
    let differences = Reaction::solve(settings, &geometry, energy, ACCURACY, &mut pes.0).unwrap();
    assert_eq!(
        reaction.summary.barrier_hartree,
        differences.summary.barrier_hartree
    );
    let curvatures = |reaction: &Reaction| reaction.reactants[1].curvatures[0];
    let change = curvatures(&reaction) / curvatures(&differences) - 1.0;
    assert!(change.abs() < 1.0e-9, "{change:e}");
}

#[test]
fn one_reactant_gives_the_reference_rate_constant_per_second() {
    let (a, b) = (1.687_200_094_604_476_8, 2.906_477_649_196_757_5);
    let geometry = Geometry {
        symbols: vec!["He".to_string(); 4],
        coordinates_bohr: vec![a, 0.0, 0.0, -a, 0.0, 0.0, 0.0, b, 0.0, 0.0, -b, 0.0],
        masses_au: vec![4.0 * AMU; 12],
        cell_angstrom: [0.0; 9],
        periodic_axes: [false; 3],
        fixed: vec![false; 12],
    };
    let directory =
        std::env::temp_dir().join(format!("spectral-instanton-well-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let write = |name: &str, x: [f64; 12]| {
        let rows: String = x
            .chunks(3)
            .map(|x| format!("He {} {} {}\n", x[0], x[1], x[2]))
            .collect();
        let path = directory.join(name);
        std::fs::write(&path, format!("4\n\n{rows}")).unwrap();
        path
    };
    let well = write(
        "well.xyz",
        [
            0.7, 0.6, 0.6, 0.6, -0.6, -0.7, -0.6, 0.6, -0.6, -0.6, -0.65, 0.6,
        ],
    );
    let mut settings = RateConstantConfig {
        saddle_symmetry_number: Some(4.0),
        saddle_electronic_degeneracy: None,
        separation_angstrom: None,
        reactants: vec![ReactantConfig {
            name: "cluster".to_string(),
            atoms: vec![0, 1, 2, 3],
            geometry: Some(well),
            symmetry_number: Some(12.0),
            electronic_degeneracy: None,
        }],
    };
    assert_eq!(settings.unit(), "1/s");
    let mut pes = Distances {
        leps: false,
        charges: 0.0,
        nearer: 0.0,
        power: 1,
    };
    let energy = pes.gradient(&geometry.coordinates_bohr).0;
    let reaction = Reaction::solve(&settings, &geometry, energy, ACCURACY, &mut pes).unwrap();
    assert!(reaction.lowest_level(energy).bound);
    for (temperature, reference) in FOUR_ATOMS {
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let k = reaction
            .rate_constants("1/s", beta, 0.0, [None; 2], Counted::default())
            .unwrap();
        let tst = k.harmonic_tst;
        close(tst.ln_value, reference, tst.numerical_bar.unwrap());
        assert!(k.recommended.is_none() && k.plain_instanton.is_none());
    }
    assert_eq!(reaction.summary.assumed.len(), 1);
    assert!(reaction.summary.assumed[0].contains("electronic_degeneracy"));

    let at_saddle = [a, 0.0, 0.0, -a, 0.0, 0.0, 0.0, b, 0.0, 0.0, -b, 0.0];
    let at_saddle = at_saddle.map(|value| value * BOHR_TO_ANGSTROM);
    settings.reactants[0].geometry = Some(write("saddle.xyz", at_saddle));
    let error = Reaction::solve(&settings, &geometry, energy, ACCURACY, &mut pes)
        .err()
        .expect("the saddle is no reactant")
        .to_string();
    assert!(error.contains("not a minimum"), "{error}");
    std::fs::remove_dir_all(directory).unwrap();
}

fn empty_report(config: &WorkflowConfig) -> WorkflowReport {
    WorkflowReport {
        schema_version: 1,
        command: WorkflowCommand::Rate,
        system: config.system.name.clone(),
        strictness: config.strictness,
        target: crate::hill::LN_KAPPA_CERTIFICATION_BAR,
        kb_convention: config.kb_convention,
        pes: "test".to_string(),
        hvp: None,
        geometry: None,
        charge: None,
        saddle: None,
        provenance: super::super::Provenance {
            git_sha: String::new(),
            crate_version: String::new(),
            blas: String::new(),
            thread_policy: String::new(),
        },
        crossover: None,
        second_pass: None,
        results: Vec::new(),
        bar_leaves_out: None,
        rate_constant: None,
        orbit_file: None,
    }
}

fn run(config: &WorkflowConfig, command: WorkflowCommand, fail: bool) -> WorkflowReport {
    run_at(config, command, fail, leps_geometry())
}

fn run_at(
    config: &WorkflowConfig,
    command: WorkflowCommand,
    fail: bool,
    geometry: Geometry,
) -> WorkflowReport {
    let mut pes = Distances {
        leps: true,
        charges: 0.0,
        nearer: 0.0,
        power: 1,
    };
    let energy = pes.gradient(&geometry.coordinates_bohr).0;
    let mut report = empty_report(config);
    report.command = command;
    let mut calls = 0;
    run_generic_monitored(
        config,
        command,
        &geometry,
        energy,
        &mut pes,
        &mut report,
        |_| {
            calls += 1;
            // Two calls around the search for the saddle, one before the rows,
            // and three for each: after its rate, after the estimate of the
            // step error, and after the search for a jump of the force.
            SurfaceSnapshot {
                failure: (fail && calls > 9).then(|| "the engine stopped".to_string()),
                ..SurfaceSnapshot::default()
            }
        },
        |_, _, _, _, _| Ok(ProductError::Estimate(Some(0.0))),
    );
    report
}

fn returned(report: &WorkflowReport) -> Vec<&RateRecord> {
    report
        .results
        .iter()
        .filter(|row| row.ln_kappa.is_some())
        .collect()
}

#[test]
fn every_returned_row_has_the_constants_of_its_recommended_and_its_plain_ln_kappa() {
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let report = run(&config, WorkflowCommand::Rate, false);
    let rows = returned(&report);
    assert_eq!(rows.len(), 2, "{:?}", report.results);
    for row in &rows {
        let k = row.rate_constant.as_ref().expect("rate constant");
        let tst = k.harmonic_tst.ln_value;
        let best = row.recommended.as_ref().unwrap();
        let recommended = k.recommended.expect("recommended");
        assert_eq!(recommended.ln_value, tst + best.ln_kappa);
        assert!(recommended.bar.unwrap() >= best.bar.unwrap());
        let plain = k.plain_instanton.expect("plain");
        assert_eq!(plain.ln_value, tst + row.ln_kappa.unwrap());
        let gap = (row.ln_kappa.unwrap() - best.ln_kappa).abs();
        assert!(plain.bar.unwrap() >= gap + best.bar.unwrap());
        assert!(plain.numerical_bar.unwrap() >= row.stopping_bar.total.unwrap());
    }

    let text = super::super::render(&report, OutputFormat::Text).unwrap();
    for part in [
        "numerical error",
        "recommended k (cm³/s)",
        "plain instanton k (cm³/s)",
        "harmonic TST k (cm³/s)",
        "Left out:",
        "anharmonicity",
    ] {
        assert!(text.contains(part), "{part} is not in\n{text}");
    }
    assert!(!text.contains("Assumed"));

    let mut two_formulas = report.clone();
    for row in &mut two_formulas.results {
        row.recommended = None;
        row.rate_constant.as_mut().unwrap().recommended = None;
    }
    let text = super::super::render(&two_formulas, OutputFormat::Text).unwrap();
    let header = text.lines().nth(3).unwrap();
    assert!(
        !header.contains("formula") && !header.contains("recommended"),
        "{text}"
    );
    assert!(!text.lines().nth(4).unwrap().contains('±'), "{text}");
    two_formulas.results[1].formula = Some(super::super::RateFormula::BendIntegrated);
    let text = super::super::render(&two_formulas, OutputFormat::Text).unwrap();
    let endings: Vec<&str> = (text.lines().skip(3).take(3))
        .filter_map(|line| line.split_whitespace().last())
        .collect();
    assert_eq!(
        endings,
        ["formula", "gaussian", "bend-integrated"],
        "{text}"
    );

    let table = super::super::render(&report, OutputFormat::Csv).unwrap();
    let mut reader = csv::Reader::from_reader(table.as_bytes());
    let header = reader.headers().unwrap().clone();
    let column = |name: &str| header.iter().position(|cell| cell == name).expect("column");
    for (record, row) in reader.records().zip(&rows) {
        let record = record.unwrap();
        let k = row.rate_constant.as_ref().unwrap();
        for (name, k) in [
            ("recommended", k.recommended.unwrap()),
            ("plain_instanton", k.plain_instanton.unwrap()),
        ] {
            let number = |name: String| record[column(&name)].parse::<f64>().unwrap();
            assert_eq!(number(format!("k_{name}")), k.value);
            assert_eq!(number(format!("k_{name}_upper")), k.upper.unwrap());
            assert_eq!(number(format!("ln_k_{name}_bar")), k.bar.unwrap());
            assert_eq!(
                number(format!("ln_k_{name}_numerical_bar")),
                k.numerical_bar.unwrap()
            );
        }
        assert_eq!(&record[column("ln_k_tst_bar")], "");
        assert_eq!(&record[column("rate_constant_unit")], "cm3/s");
    }

    let orbit = run(&config, WorkflowCommand::Orbit, false);
    assert!(orbit.rate_constant.is_none() && orbit.results[0].rate_constant.is_none());
}

#[test]
fn only_a_rate_without_the_uniform_one_asks_for_it() {
    let mut config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    config.uniform = Some(false);
    let report = run(&config, WorkflowCommand::Rate, false);
    let level = report.results[0].reactant_level.as_ref().expect("a level");
    assert_eq!(level.refusal.as_deref(), Some("it needs uniform = true"));

    config.uniform = Some(true);
    config.rate_constant = None;
    config.reactant_level_hartree = Some(-0.16);
    let orbit = run(&config, WorkflowCommand::Orbit, false);
    assert!(orbit.results[0].ln_kappa.is_some());
    assert!(orbit.results[0].reactant_level.is_none());
}

#[test]
fn a_surface_failure_at_the_reactants_keeps_ln_kappa() {
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let report = run(&config, WorkflowCommand::Rate, true);
    let rows = returned(&report);
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|row| row.rate_constant.is_none()));
    let block = report.rate_constant.as_ref().unwrap();
    assert!(block.reaction.is_none());
    assert!(block
        .refusal
        .as_ref()
        .unwrap()
        .contains("the engine stopped"));
    let text = super::super::render(&report, OutputFormat::Text).unwrap();
    assert!(
        text.contains("No rate constant: the engine stopped"),
        "{text}"
    );
}

#[test]
fn numbers_that_are_not_given_are_named() {
    let bare = r#"
        [[rate_constant.reactants]]
        name = "H"
        atoms = [0]
        [[rate_constant.reactants]]
        name = "H2"
        atoms = [1, 2]
    "#;
    let config = leps_config("", bare);
    let factors = config.rate_constant.as_ref().unwrap().factors().unwrap();
    assert_eq!(factors.assumed.len(), 2);
    assert_eq!(factors.symmetry, [1.0; 3]);
    assert_eq!(factors.electronic, [1.0; 3]);
}

#[test]
fn a_reaction_that_is_not_defined_is_refused() {
    let refusal = |extra: &str, reactants: &str| {
        let config = leps_config(extra, reactants);
        config
            .rate_constant
            .as_ref()
            .unwrap()
            .validate(&config, Some(&leps_geometry()))
            .expect_err("a refusal")
            .to_string()
    };
    let without = |line: &str| ATOM_AND_DIATOMIC.replace(line, "");
    let with = |from: &str, to: &str| ATOM_AND_DIATOMIC.replace(from, to);
    let one = "[[rate_constant.reactants]]\nname = \"H3\"\natoms = [0, 1, 2]";
    for (extra, reactants, reason) in [
        (
            SADDLE_NUMBERS,
            without("symmetry_number = 2"),
            "missing for H2",
        ),
        (
            "saddle_symmetry_number = 1",
            ATOM_AND_DIATOMIC.to_string(),
            "missing for the saddle",
        ),
        (
            SADDLE_NUMBERS,
            with("[1, 2]", "[1]"),
            "share out the atoms 0 to 2",
        ),
        (
            SADDLE_NUMBERS,
            with("[1, 2]", "[0, 1, 2]"),
            "each of them once",
        ),
        (
            SADDLE_NUMBERS,
            with("number = 2", "number = 0"),
            "must be positive",
        ),
        (
            SADDLE_NUMBERS,
            with("atoms = [0]", "atoms = [0]\nsymmetry_number = 2"),
            "is an atom",
        ),
        (
            "separation_angstrom = -1",
            ATOM_AND_DIATOMIC.to_string(),
            "positive number of angstrom",
        ),
        ("", one.to_string(), "needs a geometry"),
        (
            "",
            format!("{ATOM_AND_DIATOMIC}\n[[rate_constant.reactants]]\nname = \"X\"\natoms = []"),
            "one or two reactants, not 3",
        ),
    ] {
        let found = refusal(extra, &reactants);
        assert!(found.contains(reason), "{found}");
    }
}

#[test]
fn a_saddle_with_fixed_atoms_is_refused() {
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let mut geometry = leps_geometry();
    geometry.fixed[..3].fill(true);
    let settings = config.rate_constant.as_ref().unwrap();
    let error = settings.validate(&config, Some(&geometry)).unwrap_err();
    assert!(error.to_string().contains("free molecule"), "{error}");
}

#[test]
fn a_rate_constant_out_of_range_keeps_its_logarithm() {
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let mut report = run(&config, WorkflowCommand::Rate, false);
    let bar = 0.01;
    // The last one is in range, and its upper bound is not.
    for ln_value in [-800.0, 800.0, 709.7825] {
        let k = RateConstant::new(ln_value, Some(bar), Some(1.0e-6)).unwrap();
        let constants = report.results[0].rate_constant.as_mut().unwrap();
        constants.recommended = Some(k);
        let text = super::super::render(&report, OutputFormat::Text).unwrap();
        assert!(
            text.contains(&format!("exp({ln_value:.4} ± 0.01)")),
            "{text}"
        );

        let json = super::super::render(&report, OutputFormat::Json).unwrap();
        let json: serde_json::Value = serde_json::from_str(&json).unwrap();
        let written = &json["results"][0]["rate_constant"]["recommended"];
        assert_eq!(written["ln_value"], ln_value);
        assert_eq!(
            written["value"].as_f64(),
            Some(k.value).filter(|k| k.is_finite())
        );
        assert_eq!(written["upper"].as_f64(), k.upper.filter(|k| k.is_finite()));

        let table = super::super::render(&report, OutputFormat::Csv).unwrap();
        let mut reader = csv::Reader::from_reader(table.as_bytes());
        let column = (reader.headers().unwrap().iter())
            .position(|name| name == "k_recommended")
            .unwrap();
        let record = reader.records().next().unwrap().unwrap();
        assert_eq!(record[column].parse::<f64>().unwrap(), k.value);
    }
}

#[test]
fn reactants_that_do_not_fit_in_the_box_are_refused() {
    let config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let settings = config.rate_constant.as_ref().unwrap();
    let mut geometry = leps_geometry();
    let mut pes = Distances {
        leps: true,
        charges: 0.0,
        nearer: 0.0,
        power: 1,
    };
    let energy = pes.gradient(&geometry.coordinates_bohr).0;
    let mut refusal = |cell: [f64; 9]| {
        geometry.cell_angstrom = cell;
        Reaction::solve(settings, &geometry, energy, ACCURACY, &mut pes)
            .err()
            .map(|error| error.to_string())
    };
    let skewed = |angle: f64| {
        let (sine, cosine) = angle.to_radians().sin_cos();
        [
            70.0,
            0.0,
            0.0,
            70.0 * cosine,
            70.0 * sine,
            0.0,
            0.0,
            0.0,
            70.0,
        ]
    };
    assert_eq!(refusal(skewed(90.0)), None);
    // The edges are as long, and the nearest image is 36 angstrom away.
    for cell in [skewed(30.0), skewed(90.0).map(|edge| edge * 0.35)] {
        let error = refusal(cell).expect("a refusal");
        assert!(
            error.contains("too small to set the reactants apart"),
            "{error}"
        );
    }
}

#[test]
fn a_box_that_the_surface_does_not_see_is_no_obstacle() {
    let mut config = leps_config(SADDLE_NUMBERS, ATOM_AND_DIATOMIC);
    let mut geometry = leps_geometry();
    geometry.cell_angstrom = [25.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0];
    let refusal = |config: &WorkflowConfig| {
        let report = run_at(config, WorkflowCommand::Rate, false, geometry.clone());
        report.rate_constant.expect("a rate-constant block").refusal
    };
    assert!(refusal(&config)
        .expect("an engine sees the box")
        .contains("too small"));
    config.pes = super::super::PesConfig::Cbe {
        library: PathBuf::from("libcbe.so"),
    };
    assert_eq!(refusal(&config), None);
}

/// The decimals of a file, and a molecule that lies along no axis.
#[test]
fn a_rounded_geometry_has_the_rate_of_the_saddle() {
    let mut config = leps_config("", ATOM_AND_DIATOMIC);
    config.rate_constant = None;
    let on_the_axis = run_at(&config, WorkflowCommand::Rate, false, leps_geometry());
    let along = [0.36, -0.48, 0.8];
    let mut turned = leps_geometry();
    for atom in turned.coordinates_bohr.chunks_mut(3) {
        let z = atom[2];
        atom.copy_from_slice(&along.map(|cosine| 0.3 + cosine * z));
    }
    for decimals in [10, 6, 3] {
        let mut geometry = turned.clone();
        let unit = 10.0_f64.powi(-decimals);
        for value in &mut geometry.coordinates_bohr {
            *value = (*value * BOHR_TO_ANGSTROM / unit).round() * unit / BOHR_TO_ANGSTROM;
        }
        let report = run_at(&config, WorkflowCommand::Rate, false, geometry);
        let saddle = report.saddle.expect("the file misses the saddle");
        assert!(saddle.moved_angstrom < unit, "{}", saddle.moved_angstrom);
        for (row, exact) in report.results.iter().zip(&on_the_axis.results) {
            let refusal = &row.refusal;
            let ln_kappa = row.ln_kappa.unwrap_or_else(|| panic!("{refusal:?}"));
            close(ln_kappa, exact.ln_kappa.unwrap(), 1.0e-6);
        }
    }
}

/// A harmonic saddle of three atoms that are almost in a row.
struct AlmostLinear {
    saddle: Vec<f64>,
}

impl AlmostLinear {
    fn force(&self, moved: &[f64]) -> Vec<f64> {
        let across = [1.0, -2.0, 1.0];
        let mut force = vec![0.0; 9];
        for axis in 0..3 {
            let bend: f64 = (0..3).map(|a| across[a] * moved[3 * a + axis]).sum();
            let curvature = if axis == 2 { -0.02 } else { 0.01 };
            for a in 0..3 {
                force[3 * a + axis] += curvature * bend * across[a];
            }
        }
        let stretch = 0.2 * (moved[8] - moved[2]);
        force[8] += stretch;
        force[2] -= stretch;
        force
    }
}

impl Pes for AlmostLinear {
    fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, _: u8) -> PesDeriv {
        let mut energy = Vec::new();
        let mut gradient = Vec::new();
        for x in xs.chunks(n_dof) {
            let moved: Vec<f64> = x.iter().zip(&self.saddle).map(|(x, s)| x - s).collect();
            let force = self.force(&moved);
            energy.push(0.5 * force.iter().zip(&moved).map(|(f, x)| f * x).sum::<f64>());
            gradient.extend(force);
        }
        PesDeriv {
            energy,
            gradient: Some(gradient),
            hessian: None,
        }
    }

    fn product(&mut self, _: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        Ok(self.force(v))
    }
}

#[test]
fn an_almost_linear_saddle_has_one_warning_for_all_temperatures() {
    let mut config = leps_config("", ATOM_AND_DIATOMIC);
    config.rate_constant = None;
    for (off, warned) in [(1.0e-6, false), (1.0e-4, true), (0.3, false)] {
        let mut geometry = leps_geometry();
        geometry.coordinates_bohr[3] = off;
        let mut surface = AlmostLinear {
            saddle: geometry.coordinates_bohr.clone(),
        };
        let mut report = empty_report(&config);
        run_generic_monitored(
            &config,
            WorkflowCommand::Rate,
            &geometry,
            0.0,
            &mut surface,
            &mut report,
            |_| SurfaceSnapshot::default(),
            |_, _, _, _, _| Ok(ProductError::Estimate(Some(0.0))),
        );
        assert_eq!(report.results.len(), 2);
        for row in &report.results {
            let text = row.warning.as_deref().unwrap_or_default();
            assert_eq!(
                text.contains("bohr in the saddle. This is almost linear"),
                warned,
                "{off} {text}"
            );
        }
        let text = super::super::render(&report, OutputFormat::Text).unwrap();
        let notes = text.matches("almost linear").count();
        assert_eq!(notes, usize::from(warned), "{text}");
        assert_eq!(
            text.contains("250, 200 K warning: the largest distance"),
            warned,
            "{text}"
        );
    }
}

#[test]
fn rows_without_a_check_for_a_resonance_say_so_in_one_note() {
    let config = leps_config("", ATOM_AND_DIATOMIC);
    let mut report = run(&config, WorkflowCommand::Rate, false);
    for row in &mut report.results {
        row.warning = Some("a warning".to_string());
        row.resonance = Some(ResonanceSummary {
            refusal: Some("the reason".to_string()),
            ..Default::default()
        });
    }
    let text = super::super::render(&report, OutputFormat::Text).unwrap();
    assert!(text.contains("250, 200 K warning: a warning\n"), "{text}");
    assert!(
        text.contains("250, 200 K not checked for a resonance of the bend: the reason\n"),
        "{text}"
    );
}

#[test]
fn a_geometry_far_from_the_saddle_is_refused() {
    let mut config = leps_config("", ATOM_AND_DIATOMIC);
    config.rate_constant = None;
    let mut geometry = leps_geometry();
    // The symmetric stretch of 0.45 angstrom, still with one unstable mode.
    geometry.coordinates_bohr[2] -= 0.85;
    geometry.coordinates_bohr[8] += 0.85;
    let report = run_at(&config, WorkflowCommand::Rate, false, geometry);
    for row in &report.results {
        let refusal = row.refusal.as_ref().expect("no saddle");
        assert_eq!(refusal.kind, "invalid-input");
        assert!(refusal.reason.contains("Optimise"), "{}", refusal.reason);
    }
}

#[test]
fn a_value_below_the_range_of_the_numbers_keeps_its_logarithm() {
    let k = RateConstant::new(-1000.0, Some(0.1), Some(0.01)).unwrap();
    assert_eq!(k.value, 0.0);
    assert_eq!(k.lower, Some(0.0));
    assert!(k.upper.unwrap() > 0.0);
    assert_eq!(k.ln_value, -1000.0);
    assert!(RateConstant::new(f64::NAN, Some(0.1), Some(0.01)).is_err());
    assert!(RateConstant::new(0.0, Some(f64::NAN), Some(0.01)).is_err());
    assert!(RateConstant::new(0.0, None, Some(f64::NAN)).is_err());
}

/// H-C-C-H from springs and a barrier along sums of distances. Each term is
/// `k s²/2 + c s³ + q s⁴` with `s = Σ aᵢ rᵢ − at`.
struct Chain(Vec<Spring>);

struct Spring {
    k: [f64; 3],
    at: f64,
    parts: Vec<(usize, usize, f64)>,
}

impl Chain {
    fn new(barrier: [f64; 3], [ends, middle, across]: [f64; 3], far: ([f64; 3], f64, f64)) -> Self {
        let spring = |k: [f64; 3], at, parts: &[(usize, usize, f64)]| Spring {
            k,
            at,
            parts: parts.to_vec(),
        };
        let stiff = 0.042_268_293_335_302;
        Self(vec![
            spring(barrier, 0.0, &[(0, 1, 1.0), (2, 3, -1.0)]),
            spring([0.2, 0.0, 0.0], ends, &[(0, 1, 1.0), (2, 3, 1.0)]),
            spring([0.510_887_429_775_861, 0.0, 0.0], middle, &[(1, 2, 1.0)]),
            spring([stiff, 0.0, 0.0], across, &[(0, 2, 1.0)]),
            spring([stiff, 0.0, 0.0], across, &[(1, 3, 1.0)]),
            spring(far.0, far.1, &[(0, 3, 1.0), (0, 1, far.2), (2, 3, -far.2)]),
            spring(far.0, far.1, &[(0, 3, 1.0), (0, 1, -far.2), (2, 3, far.2)]),
        ])
    }

    /// Energy, gradient and the product of the Hessian with `v`.
    fn all(&self, x: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let (mut energy, mut gradient, mut product) = (0.0, vec![0.0; x.len()], vec![0.0; x.len()]);
        for Spring { k, at, parts } in &self.0 {
            let bonds: Vec<_> = (parts.iter())
                .map(|&(i, j, share)| {
                    let apart = |of: &[f64]| [0, 1, 2].map(|n| of[3 * i + n] - of[3 * j + n]);
                    let (r, w) = (apart(x), apart(v));
                    let length = r.iter().map(|r| r * r).sum::<f64>().sqrt();
                    let unit = r.map(|r| r / length);
                    let along: f64 = unit.iter().zip(w).map(|(u, w)| u * w).sum();
                    let bent = [0, 1, 2].map(|n| (w[n] - along * unit[n]) / length);
                    (i, j, share, length, unit, along, bent)
                })
                .collect();
            let s = bonds.iter().map(|b| b.2 * b.3).sum::<f64>() - at;
            let moved: f64 = bonds.iter().map(|b| b.2 * b.5).sum();
            energy += s * s * (0.5 * k[0] + s * (k[1] + s * k[2]));
            let slope = s * (k[0] + s * (3.0 * k[1] + 4.0 * s * k[2]));
            let curvature = k[0] + s * (6.0 * k[1] + 12.0 * s * k[2]);
            for (i, j, share, _, unit, _, bent) in bonds {
                for n in 0..3 {
                    let first = share * slope * unit[n];
                    let second = share * (curvature * moved * unit[n] + slope * bent[n]);
                    for (atom, sign) in [(i, 1.0), (j, -1.0)] {
                        gradient[3 * atom + n] += sign * first;
                        product[3 * atom + n] += sign * second;
                    }
                }
            }
        }
        (energy, gradient, product)
    }
}

impl Pes for Chain {
    fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, _: u8) -> PesDeriv {
        let all = |x: &[f64]| self.all(x, &vec![0.0; x.len()]);
        let (energy, gradients): (Vec<_>, Vec<_>) =
            (xs.chunks(n_dof)).map(|x| (all(x).0, all(x).1)).unzip();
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
        Ok(self.all(x, v).2)
    }
}

/// The row at `temperature` for the saddle of `pes` with this dihedral in degrees.
fn chain_row(pes: &mut Chain, dihedral: f64, temperature: f64, number: f64) -> RateRecord {
    let (s, c) = dihedral.to_radians().sin_cos();
    let bond = |stretch: f64, turned: f64| {
        let scale = 1.0 + stretch / 5.33_f64.sqrt();
        [2.2 * scale, turned, 0.7 * scale]
    };
    let place = |[a, _, h]: [f64; 3], [b, y, z]: [f64; 3]| {
        let last = [b * c, b * s + y, 2.8 + z];
        [
            a, 0.0, -h, 0.0, 0.0, 0.0, 0.0, 0.0, 2.8, last[0], last[1], last[2],
        ]
    };
    let geometry = Geometry {
        symbols: ["H", "C", "C", "H"].map(String::from).to_vec(),
        coordinates_bohr: place(bond(0.0, 0.0), bond(0.0, 0.0)).to_vec(),
        masses_au: [1.0, 12.0, 12.0, 1.0].map(|m| [m * AMU; 3]).concat(),
        cell_angstrom: [0.0; 9],
        periodic_axes: [false; 3],
        fixed: vec![false; 12],
    };
    let well = place(bond(0.45, 0.0), bond(-0.45, 0.2)).map(|x| x * BOHR_TO_ANGSTROM);
    let rows: String = (well.chunks(3).zip(&geometry.symbols))
        .map(|(x, symbol)| format!("{symbol} {} {} {}\n", x[0], x[1], x[2]))
        .collect();
    let file = std::env::temp_dir().join(format!(
        "spectral-instanton-chain-{}-{dihedral}-{temperature}-{number}.xyz",
        std::process::id()
    ));
    std::fs::write(&file, format!("4\n\n{rows}")).unwrap();
    let config = toml::from_str::<WorkflowConfig>(&format!(
        r#"
        temperatures = [{temperature:?}]
        [system]
        name = "chain"
        geometry = "chain.xyz"
        molecule = true
        [pes]
        kind = "rgpot"
        engine = "engine.so"
        config = "engine.capnp"
        [rate_constant]
        saddle_symmetry_number = {number:?}
        [[rate_constant.reactants]]
        name = "well"
        atoms = [0, 1, 2, 3]
        geometry = {file:?}
        symmetry_number = 1.0
        "#
    ))
    .expect("test configuration");
    let energy = pes.all(&geometry.coordinates_bohr, &[0.0; 12]).0;
    let mut report = empty_report(&config);
    run_generic_monitored(
        &config,
        WorkflowCommand::Rate,
        &geometry,
        energy,
        pes,
        &mut report,
        |_| SurfaceSnapshot::default(),
        |_, _, _, _, _| Ok(ProductError::Estimate(Some(0.0))),
    );
    std::fs::remove_file(file).unwrap();
    let shared = (report.rate_constant.as_ref()).unwrap_or_else(|| panic!("{:?}", report.results));
    assert_eq!(shared.refusal, None);
    report.results.remove(0)
}

#[test]
fn the_rate_constants_count_the_orbits_of_each_saddle() {
    // The orbit of a twisted saddle is planar.
    let mut twisted = Chain::new(
        [-0.029_978_830_974_014, 0.0, 0.004_927_024_042_514_6],
        [4.617_358_552_246_078_5, 2.8, 4.134_005_321_718_877_5],
        (
            [0.000_591_304_895_573_913, -0.02, 0.01],
            5.975_209_277_392_163,
            0.6,
        ),
    );
    // That of a planar one is not.
    let mut planar = Chain::new(
        [-0.055_434_712_650_724, 0.0, 0.011_444_779_696_549_9],
        [
            4.616_110_463_738_84,
            2.799_111_134_912_442,
            4.144_580_022_655_119,
        ],
        (
            [0.016_297_841_184_256, -0.016_66, 0.01],
            4.190_433_776_968_833,
            1.0046,
        ),
    );
    let check = |row: &RateRecord, orbits: Option<f64>| {
        let k = row.rate_constant.as_ref().expect("rate constant");
        assert_eq!([k.recommended_orbits, k.plain_orbits], [orbits; 2]);
        let count = orbits.map_or(0.0, f64::ln);
        let tst = k.harmonic_tst.ln_value;
        let best = row.recommended.as_ref().unwrap().ln_kappa;
        for (k, kappa) in [
            (k.recommended.unwrap(), best),
            (k.plain_instanton.unwrap(), row.ln_kappa.unwrap()),
        ] {
            assert!((k.ln_value - tst - kappa - count).abs() < 1.0e-12);
        }
    };
    let shared = chain_row(&mut twisted, 150.0, 150.0, 0.5);
    check(&shared, Some(0.5));
    // One for each two saddles, as the number 1 says it already.
    let by_hand = chain_row(&mut twisted, 150.0, 150.0, 1.0);
    check(&by_hand, None);
    let [counted, given] = [&shared, &by_hand].map(|row| {
        let k = row.rate_constant.as_ref().unwrap();
        k.plain_instanton.unwrap().ln_value
    });
    assert!((counted - given).abs() < 1.0e-12);
    check(&chain_row(&mut planar, 0.0, 180.0, 1.0), Some(2.0));

    // The mode out of the plane is soft, and the bar says what that does.
    let k = shared.rate_constant.as_ref().unwrap();
    let excess = k.soft_mirror_mode.expect("a soft mode");
    let bar = shared.recommended.as_ref().unwrap().bar.unwrap();
    assert!((excess - 0.147).abs() < 1.0e-3, "{excess}");
    for k in [k.recommended.unwrap(), k.plain_instanton.unwrap()] {
        assert!(k.bar.unwrap() >= bar + excess);
    }
}

/// Hydrogen that leaves a diatomic from the side, over a barrier in the sum of its two
/// distances, with a pass at either end, `ridge` between them in kcal/mol, and a path that
/// leans to the other pass by `lean`.
fn hop_row(ends: [f64; 2], surface: [f64; 2], temperature: f64) -> RateRecord {
    let number = if ends[0] == ends[1] { 2.0 } else { 1.0 };
    let mut report = hop_beside(ends, &[], surface, temperature, [1.0, number]);
    let place = report.second_pass.as_ref().expect("a second pass");
    assert_eq!((place.image, &place.refusal), (number == 2.0, &None));
    report.results.remove(0)
}

/// The same with atoms of the masses `beside` that watch, in the plane that mirrors one end to
/// the other. Two of them, on either side, hold the hydrogen in that of the three.
fn hop_beside(
    ends: [f64; 2],
    beside: &[f64],
    [ridge, lean]: [f64; 2],
    temperature: f64,
    [saddle, well]: [f64; 2],
) -> WorkflowReport {
    const KCAL: f64 = 1.0 / 627.509_5;
    const APART: f64 = 0.68;
    const BOND: f64 = 2.6;
    const SUM: f64 = 4.8;
    let (high, wide, ridge, lean) = (10.5 * KCAL, 1.09_f64, ridge * KCAL, lean * KCAL);
    let spring = |k: [f64; 3], at, away: f64| Spring {
        k,
        at,
        parts: vec![(0, 1, 1.0 + away), (0, 2, 1.0 - away)],
    };
    let (part, back) = (lean / 6.0, lean * APART * APART / 0.01);
    let mut pes = Chain(vec![
        spring(
            [-high / wide.powi(2), 0.0, 0.25 * high / wide.powi(4)],
            SUM,
            0.0,
        ),
        Spring {
            k: [-4.0 * ridge / APART.powi(2), 0.0, ridge / APART.powi(4)],
            at: 0.0,
            parts: vec![(0, 1, 1.0), (0, 2, -1.0)],
        },
        Spring {
            k: [0.22, 0.0, 0.0],
            at: BOND,
            parts: vec![(1, 2, 1.0)],
        },
        // The path leans towards the other pass, and both saddles stay in their places.
        spring([0.0, part, 0.0], SUM, 1.0),
        spring([0.0, part, 0.0], SUM, -1.0),
        spring([-0.01, -2.0 * part, 0.0], SUM, 0.0),
        spring([0.01, 0.0, 0.0], SUM + back, 0.0),
    ]);
    let (r, s) = (0.5 * (SUM + APART), 0.5 * (SUM - APART));
    let y = 0.5 * (r * r - s * s) / BOND;
    let x = (r * r - (y + 0.5 * BOND).powi(2)).sqrt();
    let watching: Vec<[f64; 3]> = (0..beside.len())
        .map(|i| match i {
            0 => [x + 0.2, 0.0, 4.0],
            1 => [x, 0.0, -4.3],
            _ => {
                let (turn, far) = (0.5 * i as f64 - 0.7, 4.0 + 3.0 * (i % 2) as f64);
                [-far * turn.sin(), 0.0, far * turn.cos()]
            }
        })
        .collect();
    let place = |x: f64| {
        let three = [x, y, 0.0, 0.0, -0.5 * BOND, 0.0, 0.0, 0.5 * BOND, 0.0];
        [three.to_vec(), watching.concat()].concat()
    };
    let start = place(x);
    let mut hold = |i: usize, j: usize, k: f64| {
        let apart = [0, 1, 2].map(|n| start[3 * i + n] - start[3 * j + n]);
        pes.0.push(Spring {
            k: [k, 0.0, 0.0],
            at: apart.iter().map(|r| r * r).sum::<f64>().sqrt(),
            parts: vec![(i, j, 1.0)],
        });
    };
    for i in 3..3 + beside.len() {
        hold(i, 1, 1.0);
        hold(i, 2, 1.0);
        (3..i).rev().take(2).for_each(|j| hold(i, j, 1.0));
        if i < 5 {
            hold(0, i, 0.002);
        }
    }
    let atoms = 3 + beside.len();
    let geometry = Geometry {
        symbols: (0..atoms)
            .map(|i| if i == 0 { "H" } else { "O" }.to_string())
            .collect(),
        coordinates_bohr: start,
        masses_au: [&[1.0, ends[0], ends[1]], beside]
            .concat()
            .iter()
            .flat_map(|m| [m * AMU; 3])
            .collect(),
        cell_angstrom: [0.0; 9],
        periodic_axes: [false; 3],
        fixed: vec![false; 3 * atoms],
    };
    let rows: String = (place(x - 0.4).chunks(3).zip(&geometry.symbols))
        .map(|(x, symbol)| {
            let [a, b, c] = [x[0], x[1], x[2]].map(|x| x * BOHR_TO_ANGSTROM);
            format!("{symbol} {a} {b} {c}\n")
        })
        .collect();
    let file = std::env::temp_dir().join(format!(
        "spectral-instanton-hop-{}-{}-{atoms}-{temperature}.xyz",
        std::process::id(),
        ends[1]
    ));
    std::fs::write(&file, format!("{atoms}\n\n{rows}")).unwrap();
    let all: Vec<usize> = (0..atoms).collect();
    let config = toml::from_str::<WorkflowConfig>(&format!(
        r#"
        temperatures = [{temperature:?}]
        [system]
        name = "hop"
        geometry = "hop.xyz"
        molecule = true
        [pes]
        kind = "rgpot"
        engine = "engine.so"
        config = "engine.capnp"
        [rate_constant]
        saddle_symmetry_number = {saddle:?}
        [[rate_constant.reactants]]
        name = "well"
        atoms = {all:?}
        geometry = {file:?}
        symmetry_number = {well:?}
        "#
    ))
    .expect("test configuration");
    let energy = pes.all(&geometry.coordinates_bohr, &vec![0.0; 3 * atoms]).0;
    let mut report = empty_report(&config);
    run_generic_monitored(
        &config,
        WorkflowCommand::Rate,
        &geometry,
        energy,
        &mut pes,
        &mut report,
        |_| SurfaceSnapshot::default(),
        |_, _, _, _, _| Ok(ProductError::Estimate(Some(0.0))),
    );
    std::fs::remove_file(file).unwrap();
    report
}

/// Two passes are one saddle twice where the ends are equal, and the symmetry number has
/// both. A little more mass at one end makes two saddles of them and does not change the rate.
#[test]
fn the_two_passes_that_a_symmetry_makes_count_once() {
    for (surface, temperature) in [([1.5, 3.3], 260.0), ([1.0, 4.0], 145.0)] {
        let [equal, near] = [16.0, 16.001].map(|end| hop_row([16.0, end], surface, temperature));
        let of = |row: &RateRecord| {
            let k = row.rate_constant.as_ref().expect("a rate constant");
            let best = row.recommended.as_ref().expect("a rate");
            assert_eq!(best.formula, Formula::TwoPasses);
            assert_eq!(k.recommended_orbits, Some(1.0));
            let ln_k = k.recommended.expect("a rate constant").ln_value;
            assert!((ln_k - k.harmonic_tst.ln_value - best.ln_kappa).abs() < 1.0e-12);
            (best.ln_kappa, ln_k, best.bar.expect("a bar"))
        };
        let ((kappa, k, bar), (kappas, ks, _)) = (of(&equal), of(&near));
        assert!(
            (kappas - kappa - 2.0_f64.ln()).abs() < 1.0e-3,
            "{kappas} {kappa}"
        );
        assert!((ks - k).abs() < 1.0e-3 && bar < 1.5, "{ks} and {k}, {bar}");
    }
}

/// Ten equal atoms have more names than are looked at. The exchange of the two ends is still
/// found, and where it is none the row says that the symmetry number may count it.
#[test]
fn the_image_of_a_molecule_with_many_equal_atoms_counts_once() {
    let of = |end: f64, beside: &[f64], numbers: [f64; 2]| {
        let mut report = hop_beside([16.0, end], beside, [1.5, 3.3], 260.0, numbers);
        let place = report.second_pass.take().expect("a second pass");
        (place, report.results.remove(0))
    };
    let rate = |row: &RateRecord| {
        let k = row.rate_constant.as_ref().expect("a rate constant");
        let best = row.recommended.as_ref().expect("a rate");
        let ln_k = k.recommended.expect("a rate constant").ln_value;
        assert_eq!((best.formula, row.status), (Formula::TwoPasses, "ok"));
        assert_eq!(k.recommended_orbits, Some(1.0));
        assert!((ln_k - k.harmonic_tst.ln_value - best.ln_kappa).abs() < 1.0e-12);
        (best.ln_kappa, ln_k)
    };
    // The mirror image is in the symmetry number of the saddle.
    let (place, row) = of(16.0, &[16.0; 8], [0.5, 1.0]);
    assert!(place.image, "{:?}", place.refusal);
    let (kappa, k) = rate(&row);
    // No two atoms are equal, each saddle and the well have a mirror image of their own, and
    // the rate has both saddles.
    let apart = [
        15.993, 15.995, 15.997, 15.999, 16.002, 16.003, 16.005, 16.007,
    ];
    let (place, row) = of(16.001, &apart, [0.5; 2]);
    assert!(!place.image);
    let (kappas, ks) = rate(&row);
    let twice = kappas - kappa - 2.0_f64.ln();
    assert!(twice.abs() < 1.0e-3, "{kappas} {kappa}");
    assert!((ks - k).abs() < 1.0e-3, "{ks} {k}");

    let (place, row) = of(16.001, &[16.0; 8], [0.5; 2]);
    assert_eq!(row.status, "uncertain");
    let why = place.refusal.expect("a reason");
    assert!(why.contains("too many equal atoms"), "{why}");
}

mod cbe {
    use super::*;
    use crate::cbe::{cbe_test_guard, locate_cbe_library};
    use crate::workflow::{execute, PesConfig};

    /// Table V of `doi:10.1063/1.4996339` lists the instanton rate constants;
    /// the harmonic ones are from a separate program on the same surface.
    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn h_ch4_has_the_published_rate_constants() {
        let _serial = cbe_test_guard();
        let example = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples/config/h-ch4-cbe-rate-constant.toml");
        let mut config = WorkflowConfig::from_path(&example).expect("example configuration");
        config.pes = PesConfig::Cbe {
            library: locate_cbe_library().expect("libcbe"),
        };
        let report = execute(&config, WorkflowCommand::Rate).expect("rate constants");
        let references = [
            (300.0, 1.90e-20, 1.8e-19),
            (250.0, 2.25e-22, 4.2e-21),
            (200.0, 2.98e-25, 5.7e-23),
        ];
        assert_eq!(report.results.len(), references.len());
        for (row, (temperature, harmonic, instanton)) in report.results.iter().zip(references) {
            assert_eq!(row.temperature_k, temperature);
            let k = row.rate_constant.as_ref().expect("rate constant");
            assert_eq!(k.unit, "cm3/s");
            assert!((k.harmonic_tst.value / harmonic - 1.0).abs() < 0.005);
            let plain = k.plain_instanton.expect("plain instanton");
            assert!((plain.value / instanton - 1.0).abs() < 0.05);
            assert!(k.recommended.expect("recommended").value <= plain.value);
        }
        // Quantum dynamics on the same surface, `doi:10.1021/jp911880u`.
        for (row, exact) in report.results.iter().zip([8.4e-20, 3.1e-21]) {
            let k = row.rate_constant.as_ref().unwrap();
            for k in [k.recommended.unwrap(), k.plain_instanton.unwrap()] {
                assert!(
                    k.lower.unwrap() < exact && exact < k.upper.unwrap(),
                    "{k:?}"
                );
            }
            assert!(k.plain_instanton.unwrap().numerical_bar.unwrap() < 1.0e-3);
        }
        let bar_of = |row: &RateRecord| {
            let k = row.rate_constant.as_ref().unwrap();
            k.recommended.unwrap().numerical_bar.unwrap()
        };
        let [between, on_an_orbit, _] = &report.results[..] else {
            unreachable!()
        };
        assert!(bar_of(on_an_orbit) < 1.0e-3);
        // At 300 K the rate is read from four orbits with few calls each. Their
        // bars are far wider than their errors. The value of the same four orbits,
        // each solved from the saddle, is good to 6e-5.
        let uniform = between.uniform.as_ref().unwrap();
        let error = (uniform.ln_kappa.unwrap() - 1.657_801).abs();
        assert!(error < 1.0e-3 && error < bar_of(between), "{error:e}");
        assert!(bar_of(between) < 2.0e-2);
        let shared = report.rate_constant.as_ref().unwrap();
        let reaction = shared.reaction.as_ref().expect("reaction");
        assert!((reaction.barrier_kcal_mol - 15.01).abs() < 0.01);
        assert_eq!(reaction.symmetry_factor, 4.0);
        assert_eq!(reaction.left_out.len(), 3);
    }
}
