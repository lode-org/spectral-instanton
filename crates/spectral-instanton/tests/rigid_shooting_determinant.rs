//! The shooting determinant without the rigid motions and the phase mode of a molecule.
//!
//! Each value is held against the Hill determinant and against the eigenvalues of a ring of
//! beads, and is taken from both turning points of the orbit. The two ends of these orbits
//! differ, in the moments of inertia and in the acceleration.

use std::f64::consts::PI;

use spectral_instanton::{
    action_tolerance, cbe_masses, direct_prefactor, eigvalsh_values, hill_log_ratio_bordered,
    kink_prefactor, production_prefactor, spectral_kappa_seeded, CbePes, DirectionalProduct,
    HillOptions, OrbitOptions, Pes, PesDeriv, SiError, HILL_REMOVE, KB_DEFAULT,
};

struct Orbit {
    coeff: Vec<f64>,
    k_count: usize,
    beta: f64,
    masses: Vec<f64>,
}

impl Orbit {
    fn at(&self, phase: f64) -> Vec<f64> {
        let d = self.masses.len();
        let mut x = vec![0.0; d];
        for (k, row) in self.coeff.chunks_exact(d).enumerate() {
            let weight = (k as f64 * phase).cos();
            for (slot, value) in x.iter_mut().zip(row) {
                *slot += weight * value;
            }
        }
        x
    }

    /// The same orbit, begun at its other turning point.
    fn from_the_other_end(&self) -> Self {
        let d = self.masses.len();
        let mut coeff = self.coeff.clone();
        for row in coeff.chunks_exact_mut(d).skip(1).step_by(2) {
            row.iter_mut().for_each(|value| *value = -*value);
        }
        Self {
            coeff,
            k_count: self.k_count,
            beta: self.beta,
            masses: self.masses.clone(),
        }
    }

    /// Mass-weighted Hessians at `half + 1` even steps from one turning point to the other.
    fn hessians<P: Pes>(&self, pes: &mut P, half: usize) -> Vec<Vec<f64>> {
        let d = self.masses.len();
        (0..=half)
            .map(|node| {
                let x = self.at(PI * node as f64 / half as f64);
                let mut w = vec![0.0; d * d];
                for column in 0..d {
                    let mut v = vec![0.0; d];
                    v[column] = 1.0 / self.masses[column].sqrt();
                    let image = pes.directional(&x, &v).expect("product").value;
                    for row in 0..d {
                        w[row * d + column] = image[row] / self.masses[row].sqrt();
                    }
                }
                for row in 0..d {
                    for column in 0..row {
                        let mean = 0.5 * (w[row * d + column] + w[column * d + row]);
                        w[row * d + column] = mean;
                        w[column * d + row] = mean;
                    }
                }
                w
            })
            .collect()
    }
}

/// `-1/2 ln det'` of a ring of `2 half` beads on the orbit, on the scale of the Hill value.
///
/// The ring runs to the far turning point and back, so its Hessian splits into the
/// displacements that are even in the time and those that are odd.
fn ring_log_det(w: &[Vec<f64>], d: usize, beta: f64) -> f64 {
    let half = w.len() - 1;
    let beads = 2 * half;
    let step2 = (beta / beads as f64).powi(2);
    let mut values = Vec::with_capacity(beads * d);
    for (first, last) in [(0, half), (1, half - 1)] {
        let nodes = last - first + 1;
        let n = nodes * d;
        let mut a = vec![0.0; n * n];
        for node in 0..nodes {
            for row in 0..d {
                for column in 0..d {
                    a[(node * d + row) * n + node * d + column] =
                        step2 * w[first + node][row * d + column];
                }
                let at = node * d + row;
                a[at * n + at] += 2.0;
                if node + 1 < nodes {
                    // An end bead of the even part stands for one bead, any other for two.
                    let end = first == 0 && (node == 0 || node + 2 == nodes);
                    let link = if end { -2.0_f64.sqrt() } else { -1.0 };
                    a[at * n + at + d] = link;
                    a[(at + d) * n + at] = link;
                }
            }
        }
        values.extend(eigvalsh_values(&a, n).expect("ring spectrum"));
    }
    values.sort_by(|left, right| left.abs().total_cmp(&right.abs()));
    let kept = &values[HILL_REMOVE..];
    assert_eq!(kept.iter().filter(|value| **value < 0.0).count(), 1);
    HILL_REMOVE as f64 * (beads as f64).ln()
        - 0.5 * kept.iter().map(|value| value.abs().ln()).sum::<f64>()
}

/// Every shooting determinant of `orbit`, from both ends, against the Hill value and a ring.
fn compare<P: Pes>(
    name: &str,
    orbit: &Orbit,
    pes: &mut P,
    nodes: usize,
    beads: [usize; 3],
    tolerance: f64,
) {
    let d = orbit.masses.len();
    let half = orbit.hessians(pes, nodes / 2);
    let full: Vec<f64> = (0..nodes)
        .flat_map(|node| half[node.min(nodes - node)].clone())
        .collect();
    let hill = hill_log_ratio_bordered(
        &full,
        nodes,
        d,
        orbit.beta,
        &orbit.coeff,
        orbit.k_count,
        &orbit.masses,
        HILL_REMOVE,
        None,
        true,
    )
    .expect("Hill determinant")
    .raw;
    // The error of a ring goes as even powers of its step; two of them are taken out.
    let [coarse, middle, fine] = beads.map(|beads| {
        let w = orbit.hessians(pes, beads / 2);
        ring_log_det(&w, d, orbit.beta)
    });
    let first = [(4.0 * middle - coarse) / 3.0, (4.0 * fine - middle) / 3.0];
    let ring = (16.0 * first[1] - first[0]) / 15.0;
    println!("{name}: Hill {hill:.6}, ring {ring:.6}");
    assert!((ring - hill).abs() < tolerance, "ring {ring}, Hill {hill}");

    for (end, orbit) in [("first", orbit), ("second", &orbit.from_the_other_end())] {
        let (c, k, beta, m) = (&orbit.coeff, orbit.k_count, orbit.beta, &orbit.masses);
        let whole = production_prefactor(c, k, beta, m, pes, HILL_REMOVE).expect("production");
        let kink = kink_prefactor(c, k, beta, m, pes, HILL_REMOVE).expect("kink");
        let direct = direct_prefactor(c, k, beta, m, pes, HILL_REMOVE).expect("direct");
        for (log_det, bar) in [
            (whole.log_det, whole.bar),
            (kink.log_det, kink.bar),
            (direct.log_det, direct.bar),
        ] {
            println!("{name}: shooting from the {end} end {log_det:.6}");
            for reference in [hill, ring] {
                assert!(
                    (log_det - reference).abs() < bar + tolerance,
                    "{log_det} from the {end} end, reference {reference}"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn h_ch4_has_the_hill_and_the_ring_determinant_from_both_ends() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("saddle");
    let saddle: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|word| f64::from_le_bytes(word.try_into().expect("f64")))
        .collect();
    let mut pes = CbePes::open_located().expect("libcbe");
    let e_ts = pes.evaluate(&saddle, 1, saddle.len(), 0).energy[0];
    for (temperature, nodes, beads, tolerance) in [
        (300.0, 128, [32, 64, 128], 1e-4),
        (150.0, 512, [64, 128, 256], 1e-3),
    ] {
        let solved = spectral_kappa_seeded(
            &mut pes,
            &saddle,
            e_ts,
            temperature,
            None,
            None,
            0,
            Some(action_tolerance()),
            &OrbitOptions::default(),
            &HillOptions::default(),
        )
        .expect("orbit");
        let orbit = Orbit {
            coeff: solved.instanton.coeff.clone(),
            k_count: solved.instanton.k_count,
            beta: 1.0 / (KB_DEFAULT * temperature),
            masses: cbe_masses(),
        };
        let name = format!("H + CH4 at {temperature} K");
        compare(&name, &orbit, &mut pes, nodes, beads, tolerance);
    }
}

/// The full matrix of an upper triangle. The digits of the file leave a trace of the
/// translations, which is taken out.
fn without_translations(upper: &[f64], root: &[f64]) -> Vec<f64> {
    let d = root.len();
    let mut w = vec![0.0; d * d];
    let mut entries = upper.iter();
    for row in 0..d {
        for column in row..d {
            let entry = *entries.next().expect("upper triangle");
            w[row * d + column] = entry;
            w[column * d + row] = entry;
        }
    }
    let total: f64 = root.iter().step_by(3).map(|root| root * root).sum();
    for along_rows in [true, false] {
        for line in 0..d {
            let place = |at: usize| {
                if along_rows {
                    line * d + at
                } else {
                    at * d + line
                }
            };
            for axis in 0..3 {
                let atoms = || (axis..d).step_by(3);
                let share: f64 = atoms().map(|at| w[place(at)] * root[at]).sum();
                for at in atoms() {
                    w[place(at)] -= share * root[at] / total;
                }
            }
        }
    }
    w
}

/// The Hessian of HCOH along its orbit to H2CO at 450 K, from GFN2-xTB.
///
/// `testdata/hcoh_450k.json` holds cosines of the orbit in bohr, and of the upper triangle of
/// the mass-weighted Hessian without its part along the translations.
struct Hcoh {
    orbit: Orbit,
    hessian: Vec<Vec<f64>>,
}

impl Hcoh {
    fn load() -> Self {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(root.join("testdata/hcoh_450k.json")).expect("data");
        let data: serde_json::Value = serde_json::from_str(&text).expect("JSON");
        let numbers = |value: &serde_json::Value| -> Vec<f64> {
            let list = value.as_array().expect("list");
            list.iter().map(|v| v.as_f64().expect("number")).collect()
        };
        let rows = |name: &str| -> Vec<Vec<f64>> {
            let list = data[name].as_array().expect("rows");
            list.iter().map(numbers).collect()
        };
        let orbit = rows("orbit");
        let root: Vec<f64> = numbers(&data["masses"])
            .iter()
            .flat_map(|mass| [mass.sqrt(); 3])
            .collect();
        let hessian = rows("hessian")
            .iter()
            .map(|upper| without_translations(upper, &root))
            .collect();
        let number = |name: &str| data[name].as_f64().expect("number");
        Self {
            orbit: Orbit {
                k_count: orbit.len(),
                coeff: orbit.concat(),
                beta: 1.0 / (number("boltzmann") * number("temperature")),
                masses: root.iter().map(|root| root * root).collect(),
            },
            hessian,
        }
    }

    /// Phase of a point of the orbit. The transferred hydrogen moves one way along x.
    fn phase(&self, x: &[f64]) -> f64 {
        const HYDROGEN_X: usize = 9;
        let (mut low, mut high) = (0.0, PI);
        let rising = self.orbit.at(PI)[HYDROGEN_X] > self.orbit.at(0.0)[HYDROGEN_X];
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if (self.orbit.at(middle)[HYDROGEN_X] < x[HYDROGEN_X]) == rising {
                low = middle;
            } else {
                high = middle;
            }
        }
        0.5 * (low + high)
    }
}

impl Pes for Hcoh {
    fn evaluate(&mut self, _: &[f64], n_geom: usize, _: usize, _: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let phase = self.phase(x);
        let d = v.len();
        let root: Vec<f64> = self.orbit.masses.iter().map(|mass| mass.sqrt()).collect();
        let cosines: Vec<f64> = (0..self.hessian.len())
            .map(|k| (k as f64 * phase).cos())
            .collect();
        let mut value = vec![0.0; d];
        for row in 0..d {
            for column in 0..d {
                let w: f64 = self
                    .hessian
                    .iter()
                    .zip(&cosines)
                    .map(|(part, cosine)| part[row * d + column] * cosine)
                    .sum();
                value[row] += root[row] * w * root[column] * v[column];
            }
        }
        let scale = value.iter().fold(0.0_f64, |most, a| most.max(a.abs()));
        Ok(DirectionalProduct::quadratic(value, 64, scale))
    }
}

#[test]
fn hcoh_has_the_hill_and_the_ring_determinant_from_both_ends() {
    let mut pes = Hcoh::load();
    let orbit = Hcoh::load().orbit;
    compare("HCOH at 450 K", &orbit, &mut pes, 128, [32, 64, 128], 1e-4);
}
