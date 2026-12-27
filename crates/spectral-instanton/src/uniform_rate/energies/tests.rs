use super::{Energies, OwnOrbit, Reach, Threshold};
use super::super::{ChirpMap, ColdMap, Orbit};
use crate::spectral::PI;
use crate::{cold_ln_kappa, ColdSystem, Pes, PesDeriv, SiError, KB_DEFAULT};

/// `V₀ sech²(x/a)` with a crossover at 340.71 K, less the same well on both
/// sides.
struct Wells {
    height: f64,
    width: f64,
    depth: f64,
}

impl Wells {
    fn new(depth_cm1: f64) -> Self {
        let height = 0.0239_f64;
        Self {
            height,
            width: (2.0 * height).sqrt() / (2.0 * PI * KB_DEFAULT * 340.71),
            depth: depth_cm1 / 219_474.631_363_2,
        }
    }

    /// `V`, `V'` and `V''`.
    fn at(&self, x: f64) -> [f64; 3] {
        [
            (self.height, 0.0, 1.0),
            (-self.depth, 3.2, 1.1),
            (-self.depth, -3.2, 1.1),
        ]
        .iter()
        .fold([0.0; 3], |sum, (height, centre, width)| {
            let width = width * self.width;
            let y = (x - centre * self.width) / width;
            let (tanh, square) = (y.tanh(), y.cosh().powi(-2));
            [
                sum[0] + height * square,
                sum[1] - 2.0 * height * square * tanh / width,
                sum[2] + height * square * (6.0 * tanh * tanh - 2.0) / (width * width),
            ]
        })
    }

    fn rate(&mut self, kelvin: f64) -> Result<(OwnOrbit, Energies), SiError> {
        self.rate_for(Reach::Gaussian, kelvin)
    }

    fn rate_for(&mut self, reach: Reach, kelvin: f64) -> Result<(OwnOrbit, Energies), SiError> {
        let [top, _, curvature] = self.at(0.0);
        let beta_c = 2.0 * PI / (-curvature).sqrt();
        let system = ColdSystem {
            masses: &[1.0],
            x_ts: &[0.0],
            e_ts: top,
            molecule: false,
            periodic: false,
        };
        let mut solve = |ratio: f64| {
            let beta = ratio * beta_c;
            let rate = cold_ln_kappa(self, &system, beta)?;
            OwnOrbit::new(self, &system, beta, beta_c, &rate)
        };
        let own = solve(1.0 / (KB_DEFAULT * kelvin * beta_c))?;
        let threshold = Threshold {
            beta_c,
            barrier: top,
            frequencies: vec![],
            half_rotations: 0.0,
        };
        let energies = threshold.energies(&own, reach, solve)?;
        Ok((own, energies))
    }
}

impl Pes for Wells {
    fn evaluate(&mut self, points: &[f64], _: usize, _: usize, order: u8) -> PesDeriv {
        let part = |i: usize| points.iter().map(|x| self.at(*x)[i]).collect();
        PesDeriv {
            energy: part(0),
            gradient: (order >= 1).then(|| part(1)),
            hessian: (order >= 2).then(|| part(2)),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        Ok(vec![self.at(x[0])[2] * v[0]])
    }
}

/// Exact `ln κ` of `β ∫₀^∞ N(E) e^{-βE} dE` at 60 K, from Numerov integration
/// of the wave across the barrier.
const NO_WELL: f64 = 87.435_18;
const WELLS_OF_200: f64 = 88.504_97;

#[test]
fn energies_below_the_reactants_are_not_counted() {
    let (own, energies) = Wells::new(200.0).rate(60.0).expect("rate");
    let error = own.ln_kappa - WELLS_OF_200;
    assert!(error > 0.7, "plain rate {error:+.3}");
    let error = error + energies.shift;
    assert!(error.abs() < 0.25, "from the level up {error:+.3}");
    assert!(energies.below && energies.mean < 0.0, "{energies:?}");
    assert_eq!(energies.refusal, None);
    assert!(energies.rest.total() > error.abs(), "{energies:?}");
}

#[test]
fn a_barrier_without_wells_keeps_its_rate() {
    let (own, energies) = Wells::new(0.0).rate(60.0).expect("rate");
    assert!(energies.shift.abs() < 0.02, "{energies:?}");
    assert!(!energies.below && energies.mean > 0.0, "{energies:?}");
    let error = own.ln_kappa + energies.shift - NO_WELL;
    assert!(error.abs() < 0.15, "{error:+.3}");
}

/// The fit through all seven orbits turns beyond the level here.
#[test]
fn the_integral_ends_at_the_level() {
    let (_, energies) = Wells::new(75.0).rate(50.0).expect("rate");
    assert_eq!(energies.refusal, None);
    assert!((-0.26..-0.22).contains(&energies.shift), "{energies:?}");
}

#[test]
fn a_warm_rate_is_left_alone() {
    let (_, energies) = Wells::new(200.0).rate(300.0).expect("rate");
    assert!(energies.mean > super::UNTOUCHED * energies.spread);
    assert_eq!((energies.shift, energies.rest.total()), (0.0, 0.0));
    assert!(energies.orbits_at.is_empty() && !energies.below);
}

#[test]
fn an_integral_over_a_soft_mode_is_cut_from_farther_above_the_level() {
    let mut wells = Wells::new(0.0);
    let kelvin = 145.0;
    let (_, energies) = wells.rate(kelvin).expect("rate");
    let above = energies.mean / energies.spread;
    assert!(above > super::INTEGRATED, "{above}");
    assert!(energies.orbits_at.is_empty());
    let (_, energies) = wells.rate_for(Reach::SoftMode, kelvin).expect("rate");
    assert!(!energies.orbits_at.is_empty(), "{energies:?}");
}

/// The gap and the depth from the path alone, on both kinds of angle.
#[test]
fn an_orbit_with_its_own_rate_put_on_it_is_the_same_orbit() {
    for kelvin in [250.0, 60.0] {
        let mut wells = Wells::new(100.0);
        let [top, _, curvature] = wells.at(0.0);
        let (beta, beta_c) = (1.0 / (KB_DEFAULT * kelvin), 2.0 * PI / (-curvature).sqrt());
        let system = ColdSystem {
            masses: &[1.0],
            x_ts: &[0.0],
            e_ts: top,
            molecule: false,
            periodic: false,
        };
        let rate = cold_ln_kappa(&mut wells, &system, beta).expect("rate");
        let own = OwnOrbit::new(&mut wells, &system, beta, beta_c, &rate).expect("orbit");
        let map = ChirpMap::from_parts(
            rate.map == ColdMap::Plain,
            rate.theta_star,
            rate.sigma,
            rate.amplitude_mode,
            rate.amplitude,
        )
        .expect("map");
        let orbit = Orbit::new(&rate.coeff, rate.k_count, map);
        let value = [rate.log_kappa, rate.bar];
        let again =
            OwnOrbit::with_rate(&mut wells, &system, [beta, beta_c], &orbit, value).expect("orbit");
        assert!((again.action_gap / own.action_gap - 1.0).abs() < 1.0e-7);
        assert!((again.slope - own.slope).abs() < 1.0e-6);
        assert!((again.h - own.h).abs() < 1.0e-6);
        assert_eq!(again.ln_kappa, own.ln_kappa);
    }
}
