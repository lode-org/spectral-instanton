//! An orbit on which the curvature across it falls and rises again within a short
//! time, with a jump of that curvature beside it.

use spectral_instanton::{
    cold_ln_kappa_with_options, ColdCurvature, ColdOptions, ColdSystem, Pes, PesDeriv, SiError,
    KB_DEFAULT,
};

const PI: f64 = std::f64::consts::PI;
const MASS: f64 = 1822.8885;
const HEIGHT: f64 = 12.0 * KB_DEFAULT * 300.0;

/// Wall at an angle to the path: its normal along the path and across it.
const LEAN: f64 = 0.05;

/// A Gaussian barrier along `x` with crossover at 300 K, in units of its height and
/// its width. The curvature across it is `stiffness` without a dip of `depth` about
/// `place`, and it rises by `jump` at `corner`. The orbit stays on `y = 0`.
struct Dip {
    stiffness: f64,
    jump: f64,
    corner: f64,
    depth: f64,
    place: f64,
    width: f64,
}

impl Dip {
    fn length() -> f64 {
        (2.0 * HEIGHT / MASS).sqrt() / (2.0 * PI * KB_DEFAULT * 300.0)
    }

    fn at(&self, point: &[f64]) -> (f64, [f64; 2], [f64; 4]) {
        let (x, y) = (point[0] / Self::length(), point[1] / Self::length());
        let top = (-x * x).exp();
        let beside = (x - self.place) / self.width;
        let dip = self.depth * (-beside * beside).exp();
        let dip_slope = -2.0 * beside / self.width * dip;
        let dip_bend = (4.0 * beside * beside - 2.0) / (self.width * self.width) * dip;
        let across = self.stiffness - dip;
        let mut energy = top + 0.5 * across * y * y;
        let mut gradient = [-2.0 * x * top - 0.5 * dip_slope * y * y, across * y];
        let mut hessian = [
            (4.0 * x * x - 2.0) * top - 0.5 * dip_bend * y * y,
            -dip_slope * y,
            -dip_slope * y,
            across,
        ];
        for n in [[LEAN, 1.0], [LEAN, -1.0]] {
            let past = n[0] * (x - self.corner) + n[1] * y;
            if past <= 0.0 {
                continue;
            }
            energy += 0.25 * self.jump * past * past;
            for a in 0..2 {
                gradient[a] += 0.5 * self.jump * past * n[a];
                for b in 0..2 {
                    hessian[2 * a + b] += 0.5 * self.jump * n[a] * n[b];
                }
            }
        }
        let slope = HEIGHT / Self::length();
        (
            HEIGHT * energy,
            gradient.map(|value| slope * value),
            hessian.map(|value| slope / Self::length() * value),
        )
    }
}

impl Pes for Dip {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        let (mut energy, mut gradient, mut hessian) = (vec![], vec![], vec![]);
        for x in points.chunks_exact(width).take(count) {
            let (value, slope, bend) = self.at(x);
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
        let (_, _, bend) = self.at(x);
        Ok(bend
            .chunks_exact(2)
            .map(|row| row[0] * v[0] + row[1] * v[1])
            .collect())
    }
}

/// `ln κ` comes from the orbit integrated in time from the turning point to the
/// corner and on, with the growth of the vibration across it. The first step is
/// longer than the dip lasts, and the determinant was refused there.
#[test]
fn a_curvature_that_dips_for_a_short_time_has_a_rate() {
    let mut surface = Dip {
        stiffness: 0.5,
        jump: 0.0026695,
        corner: 0.41808,
        depth: 1.508721,
        place: 0.72593,
        width: 0.60537,
    };
    let expected = 20.562322419113126;
    let system = ColdSystem {
        masses: &[MASS; 2],
        x_ts: &[0.0; 2],
        e_ts: HEIGHT,
        molecule: false,
        periodic: false,
    };
    let beta = 1.0 / (KB_DEFAULT * 100.0);
    for curvature in [ColdCurvature::Surface, ColdCurvature::Interpolated] {
        let options = ColdOptions {
            curvature,
            ..ColdOptions::default()
        };
        let rate =
            cold_ln_kappa_with_options(&mut surface, &system, beta, options).expect("a rate");
        let error = (rate.log_kappa - expected).abs();
        assert!(error <= rate.bar, "{error:e} over {:e}", rate.bar);
        assert!(rate.bar < 3.0e-4, "{:e}", rate.bar);
    }
}
