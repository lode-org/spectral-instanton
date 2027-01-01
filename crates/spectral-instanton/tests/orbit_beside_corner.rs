//! An orbit whose forces have a kink between the points of the search, beside a
//! vibration across the path that is almost unstable.

use spectral_instanton::{
    cold_ln_kappa_with_options, ColdCurvature, ColdOptions, ColdRate, ColdSystem, Pes, PesDeriv,
    SiError, KB_DEFAULT,
};

const PI: f64 = std::f64::consts::PI;
const MASS: f64 = 1822.8885;
const HEIGHT: f64 = 12.0 * KB_DEFAULT * 300.0;

/// Slope of a direction of [`Ridge`] towards the path.
const LEAN: f64 = 0.2;

/// A sech² barrier with crossover at 300 K along `x`. The curvature across it is
/// `stiffness` up to `corner` and has the slope `bend` from there on. The orbit
/// stays on `y = 0`.
struct Ridge {
    stiffness: f64,
    corner: f64,
    bend: f64,
    /// How many geometries each call asked for.
    calls: Vec<usize>,
}

impl Ridge {
    fn new(stiffness: f64, corner: f64, bend: f64) -> Self {
        Self {
            stiffness,
            corner,
            bend,
            calls: vec![],
        }
    }

    fn at(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 4]) {
        // The surface has the unit of mass with more digits.
        let width = (2.0 * HEIGHT / 1822.888_486_209).sqrt() / (2.0 * PI * KB_DEFAULT * 300.0);
        let (top, slope) = (HEIGHT / (x / width).cosh().powi(2), (x / width).tanh());
        let mut energy = top + 0.5 * self.stiffness * y * y + 20.0 * y.powi(4);
        let mut gradient = [
            -2.0 * top * slope / width,
            self.stiffness * y + 80.0 * y.powi(3),
        ];
        let mut hessian = [
            top * (6.0 * slope * slope - 2.0) / (width * width),
            0.0,
            0.0,
            self.stiffness + 240.0 * y * y,
        ];
        let across = (1.0 - LEAN * LEAN).sqrt();
        let strength = self.bend / (2.0 * across * across * LEAN);
        for n in [[LEAN, across], [LEAN, -across]] {
            let past = (n[0] * (x - self.corner) + n[1] * y).max(0.0);
            energy += strength * past.powi(3) / 6.0;
            for a in 0..2 {
                gradient[a] += 0.5 * strength * past * past * n[a];
                for b in 0..2 {
                    hessian[2 * a + b] += strength * past * n[a] * n[b];
                }
            }
        }
        (energy, gradient, hessian)
    }

    fn rate(&mut self, kelvin: f64, curvature: ColdCurvature) -> ColdRate {
        let system = ColdSystem {
            masses: &[MASS; 2],
            x_ts: &[0.0; 2],
            e_ts: HEIGHT,
            molecule: false,
            periodic: false,
        };
        let options = ColdOptions {
            curvature,
            ..ColdOptions::default()
        };
        cold_ln_kappa_with_options(self, &system, 1.0 / (KB_DEFAULT * kelvin), options)
            .expect("a rate")
    }
}

impl Pes for Ridge {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        self.calls.push(count);
        let (mut energy, mut gradient, mut hessian) = (vec![], vec![], vec![]);
        for x in points.chunks_exact(width).take(count) {
            let (value, slope, bend) = self.at(x[0], x[1]);
            energy.push(value);
            gradient.extend(slope);
            hessian.extend(bend);
        }
        PesDeriv {
            energy,
            gradient: (order > 0).then_some(gradient),
            hessian: (order > 1).then_some(hessian),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let (_, _, bend) = self.at(x[0], x[1]);
        Ok(bend
            .chunks_exact(2)
            .map(|row| row[0] * v[0] + row[1] * v[1])
            .collect())
    }
}

/// `ln κ` comes from the orbit integrated in time from the turning point to the
/// corner and on, with the growth of the vibration across it. Without the forces
/// between the points of the search it was off by 4e-4 with bars of 9e-5.
#[test]
fn an_orbit_beside_a_corner_keeps_its_bar() {
    for (kelvin, ridge, expected) in [
        (
            200.0,
            [
                0.012749904988298377,
                0.34403052428297975,
                -0.16522655663952035,
            ],
            8.90283454858689,
        ),
        (
            130.0,
            [
                0.023188236747160394,
                0.3618931719517632,
                -0.07660007466845187,
            ],
            15.95302819762661,
        ),
    ] {
        for curvature in [ColdCurvature::Surface, ColdCurvature::Interpolated] {
            let [stiffness, corner, bend] = ridge;
            let mut surface = Ridge::new(stiffness, corner, bend);
            let rate = surface.rate(kelvin, curvature);
            let miss = rate.log_kappa - expected;
            assert!(rate.bar < 1.1e-4, "{kelvin}: bar {:e}", rate.bar);
            assert!(miss.abs() < 3e-5, "{kelvin}: off by {miss:e}");
            assert!(surface.calls.contains(&(4 * rate.k_count)));
        }
    }
}

/// The points between those of the search cost nothing where the path has no
/// corner.
#[test]
fn an_orbit_without_a_corner_takes_no_more_points() {
    for curvature in [ColdCurvature::Surface, ColdCurvature::Interpolated] {
        let mut surface = Ridge::new(9.406242811482892e-5, 0.0, 0.0);
        let rate = surface.rate(130.0, curvature);
        assert!((rate.log_kappa - 10.98214908092742).abs() < 5e-6);
        assert!(!surface.calls.contains(&(4 * rate.k_count)));
    }
}

/// The barrier `exp(−u² − |u|³)` with `u = x / WIDTH`. Its curvature has a corner at
/// the top, and its products are differences of four gradients. A vibration across
/// the path stays as it is.
struct Pointed;

impl Pointed {
    const HEIGHT: f64 = 0.011_400_521_626_8;
    const WIDTH: f64 = 0.590_175_794_243_924_6;
    const ACROSS: f64 = 0.05;

    fn height(x: f64) -> f64 {
        let u = (x / Self::WIDTH).abs();
        Self::HEIGHT * (-u * u - u.powi(3)).exp()
    }

    fn slope(x: f64) -> f64 {
        let u = x / Self::WIDTH;
        -(2.0 * u + 3.0 * u * u.abs()) * Self::height(x) / Self::WIDTH
    }

    fn differences(x: f64, step: f64) -> f64 {
        let central = |h: f64| (Self::slope(x + h) - Self::slope(x - h)) / (2.0 * h);
        (4.0 * central(step) - central(2.0 * step)) / 3.0
    }
}

impl Pes for Pointed {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        let (mut energy, mut gradient, mut hessian) = (vec![], vec![], vec![]);
        for x in points.chunks_exact(width).take(count) {
            energy.push(Self::height(x[0]) + 0.5 * Self::ACROSS * x[1] * x[1]);
            gradient.extend([Self::slope(x[0]), Self::ACROSS * x[1]]);
            hessian.extend([Self::differences(x[0], 5e-3), 0.0, 0.0, Self::ACROSS]);
        }
        PesDeriv {
            energy,
            gradient: (order > 0).then_some(gradient),
            hessian: (order > 1).then_some(hessian),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let size = v[0].hypot(v[1]);
        let along = Self::differences(x[0], 5e-3 * v[0].abs() / size);
        let along = if v[0] == 0.0 { 0.0 } else { along * v[0] };
        Ok(vec![along, Self::ACROSS * v[1]])
    }
}

/// `ln κ` is an integral over the barrier, without a determinant.
#[test]
fn a_corner_that_differences_of_forces_smear_out_has_a_rate() {
    let system = ColdSystem {
        masses: &[1.007_825_03 * 1_822.888_486_209; 2],
        x_ts: &[0.0; 2],
        e_ts: Pointed::HEIGHT,
        molecule: false,
        periodic: false,
    };
    let beta = 1.0 / (KB_DEFAULT * 214.2857);
    let rate = cold_ln_kappa_with_options(&mut Pointed, &system, beta, ColdOptions::default())
        .expect("a rate");
    let miss = (rate.log_kappa - 6.202_310_093).abs();
    assert!(
        miss < rate.bar && rate.bar < 1.0e-4,
        "{miss:e} {:e}",
        rate.bar
    );
}
