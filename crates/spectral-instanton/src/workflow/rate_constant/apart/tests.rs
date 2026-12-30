use super::*;
use crate::{PesDeriv, AMU};

type Curve = Box<dyn Fn(f64) -> [f64; 3] + Send>;

/// Energies of the distances of pairs of atoms, each with its two derivatives.
struct Pairs(Vec<(usize, usize, Curve)>);

impl Pairs {
    /// Gradient and product of the Hessian with `v`.
    fn all(&self, x: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let (mut sum, mut gradient, mut product) = (0.0, vec![0.0; x.len()], vec![0.0; x.len()]);
        for (i, j, of) in &self.0 {
            let between = |y: &[f64]| [0, 1, 2].map(|k| y[3 * i + k] - y[3 * j + k]);
            let (way, turn) = (between(x), between(v));
            let r = way.iter().map(|d| d * d).sum::<f64>().sqrt();
            let [energy, first, second] = of(r);
            let along = (0..3).map(|k| way[k] * turn[k]).sum::<f64>() / r;
            sum += energy;
            for k in 0..3 {
                let unit = way[k] / r;
                let curved = second * along * unit + first / r * (turn[k] - along * unit);
                gradient[3 * i + k] += first * unit;
                gradient[3 * j + k] -= first * unit;
                product[3 * i + k] += curved;
                product[3 * j + k] -= curved;
            }
        }
        (sum, gradient, product)
    }
}

impl Pes for Pairs {
    fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, _: u8) -> PesDeriv {
        let still = vec![0.0; n_dof];
        let points = xs.chunks(n_dof).map(|x| self.all(x, &still));
        let (energy, gradient): (Vec<_>, Vec<_>) = points.map(|(e, g, _)| (e, g)).unzip();
        PesDeriv {
            energy,
            gradient: Some(gradient.concat()),
            hessian: None,
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        Ok(self.all(x, v).2)
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }
}

const STIFF: [f64; 2] = [0.35, 0.5];
const BONDS: [f64; 2] = [1.8, 2.2];

fn spring(k: f64, at: f64) -> Curve {
    Box::new(move |r| [0.5 * k * (r - at).powi(2), k * (r - at), k])
}

/// Two diatomics in a well of 500 cm⁻¹, in which both bonds are stretched.
fn complex() -> Geometry {
    let coordinates_bohr = vec![
        0.0, 0.0, 0.0, 0.0, 0.1, 1.95, 0.3, 0.0, 6.9, 0.2, -0.4, 9.25,
    ];
    Geometry {
        symbols: ["O", "H", "N", "H"].map(str::to_string).to_vec(),
        masses_au: [16.0, 1.0, 14.0, 1.0]
            .iter()
            .flat_map(|mass| [mass * AMU; 3])
            .collect(),
        coordinates_bohr,
        cell_angstrom: [0.0; 9],
        periodic_axes: [false; 3],
        fixed: vec![false; 12],
    }
}

fn surface(between: Curve) -> Pairs {
    let depth = 500.0 / HARTREE_TO_WAVENUMBER;
    let well: Curve = Box::new(move |r| {
        let value = -depth * (-0.5 * (r - 5.0).powi(2)).exp();
        let off = r - 5.0;
        [value, -off * value, (off * off - 1.0) * value]
    });
    Pairs(vec![
        (0, 1, spring(STIFF[0], BONDS[0])),
        (2, 3, spring(STIFF[1], BONDS[1])),
        (1, 2, well),
        (0, 2, between),
    ])
}

/// Half the frequencies of both diatomics.
fn exact() -> f64 {
    let reduced = |a: f64, b: f64| a * b / (a + b) * AMU;
    let frequency = |k: f64, mass: f64| 0.5 * (k / mass).sqrt();
    frequency(STIFF[0], reduced(16.0, 1.0)) + frequency(STIFF[1], reduced(14.0, 1.0))
}

fn solved(between: Curve) -> (Result<FreeLevel, SiError>, ApartCalls) {
    let accuracy = 1.0e-6;
    level_apart(
        &complex(),
        [&[0, 1], &[2, 3]],
        None,
        accuracy,
        &mut surface(between),
    )
}

fn step(from: f64) -> Curve {
    Box::new(move |r| [if r > from { -0.004 } else { 0.0 }, 0.0, 0.0])
}

#[test]
fn two_molecules_of_a_complex_have_their_own_level_far_apart() {
    let (level, calls) = solved(Box::new(|_| [0.0; 3]));
    let level = level.expect("a level");
    assert!((level.energy - exact()).abs() < 1.0e-9, "{level:?}");
    assert!(level.bar < 1.0e-9, "{level:?}");
    assert!(calls.forces < 80 && calls.hvps > 0, "{calls:?}");
}

#[test]
fn two_charges_are_taken_apart_within_the_error() {
    let (level, _) = solved(Box::new(|r| {
        [-0.05 / r, 0.05 / r.powi(2), -0.1 / r.powi(3)]
    }));
    let level = level.expect("a level");
    let off = (level.energy - exact()).abs();
    assert!(off < level.bar && level.bar < 3.0 * JUMP, "{level:?} {off}");
}

#[test]
fn another_electronic_state_far_apart_has_no_level() {
    for (from, says) in [(9.0, "jumps by -878"), (25.0, "jumps"), (60.0, "doubled")] {
        let error = solved(step(from)).0.expect_err("a jump").to_string();
        assert!(error.contains(says), "{from}: {error}");
        assert!(error.contains("electronic state"), "{error}");
    }
}
