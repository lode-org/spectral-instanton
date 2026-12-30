use super::super::{ChirpMap, ColdMap, Orbit};
use super::{ln_share, Band, Energies, Outside, OwnOrbit, Reach, Rest, Spectrum, Threshold};
use crate::outer_path::{walk, Scale};
use crate::spectral::{ExternalMotion, PI};
use crate::{cold_ln_kappa, ColdSystem, Pes, PesDeriv, SiError, KB_DEFAULT};

/// `V₀ sech²(x/a)` with a crossover at 340.71 K, less the same well on both
/// sides.
struct Wells {
    height: f64,
    width: f64,
    depth: f64,
    /// Whether the rate knows the potential beside the barrier.
    path: bool,
    /// Whether a mode across the path turns soft there.
    soft: bool,
}

impl Wells {
    fn new(depth_cm1: f64) -> Self {
        let height = 0.0239_f64;
        Self {
            height,
            width: (2.0 * height).sqrt() / (2.0 * PI * KB_DEFAULT * 340.71),
            depth: depth_cm1 / 219_474.631_363_2,
            path: false,
            soft: false,
        }
    }

    fn with_path(depth_cm1: f64) -> Self {
        Self {
            path: true,
            ..Self::new(depth_cm1)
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
        let threshold = Threshold {
            beta_c,
            barrier: top,
            frequencies: vec![],
            half_rotations: 0.0,
        };
        let outside = if self.path {
            let scale = Scale {
                level: 0.0,
                quantum: threshold.quantum(),
                width: threshold.width(),
            };
            let mut side = |sign| walk(self, &system, ExternalMotion::None, &[sign], scale);
            let mut sides = [side(1.0)?, side(-1.0)?];
            if self.soft {
                sides[0].stations[3].held = 1.0e-9;
            }
            Some(Outside::new([&sides[0], &sides[1]], 0.0, scale.quantum)?)
        } else {
            None
        };
        let mut solve = |ratio: f64| {
            let beta = ratio * beta_c;
            let rate = cold_ln_kappa(self, &system, beta)?;
            OwnOrbit::new(self, &system, beta, beta_c, &rate)
        };
        let own = solve(1.0 / (KB_DEFAULT * kelvin * beta_c))?;
        let energies = threshold.energies(&own, reach, outside.as_ref(), solve)?;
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

/// Wells just before their first level, where the flux at the level is largest,
/// deeper ones, and none, against the exact rate.
#[test]
fn the_path_beside_the_barrier_repairs_the_cold_rate() {
    for (depth, kelvin, exact, plain) in [
        (70.0, 40.0, 150.870_74, None),
        (70.0, 60.0, 88.366_98, None),
        (200.0, 40.0, 150.369_83, Some(2.5)),
        (200.0, 60.0, WELLS_OF_200, Some(0.8)),
        (0.0, 60.0, NO_WELL, None),
    ] {
        let (own, energies) = Wells::with_path(depth).rate(kelvin).expect("rate");
        assert_eq!(energies.refusal, None);
        let error = own.ln_kappa - exact;
        if let Some(plain) = plain {
            assert!(error > plain, "{depth} {kelvin}: plain {error:+.3}");
        }
        let error = error + energies.shift;
        assert!(
            error.abs() < 0.06,
            "{depth} {kelvin}: {error:+.3} {energies:?}"
        );
        assert!(energies.rest.total() < 0.1, "{energies:?}");
    }
}

/// Between two and three spreads above the level the factor of the path fades,
/// and what is left out of it goes into the bar.
#[test]
fn the_factor_of_the_path_fades_without_a_step() {
    let mut last = f64::NAN;
    for kelvin in [100.0, 130.0, 140.0, 180.0, 220.0] {
        let (own, energies) = Wells::with_path(0.0).rate(kelvin).expect("rate");
        let z = energies.mean / energies.spread;
        if z >= super::UNTOUCHED {
            assert_eq!((energies.shift, energies.rest.total()), (0.0, 0.0));
        } else if z > super::INTEGRATED {
            assert!(energies.orbits_at.is_empty());
            assert!(
                energies.shift > 0.0 && energies.shift < 0.13,
                "{kelvin} {energies:?}"
            );
            assert!(energies.rest.threshold > 0.1 * (z - super::INTEGRATED));
        }
        assert!(
            z < super::INTEGRATED || !(energies.shift > last),
            "{kelvin}: {energies:?} {}",
            own.ratio
        );
        if z >= super::INTEGRATED {
            last = energies.shift;
        }
    }
}

/// What a mode that turns soft leaves open is in the bar, not in the value, and
/// fades with the factors.
#[test]
fn a_mode_that_turns_soft_widens_the_bar() {
    for kelvin in [60.0, 130.0, 220.0] {
        let mut wells = Wells::with_path(0.0);
        let stiff = wells.rate(kelvin).expect("rate").1;
        wells.soft = true;
        let soft = wells.rate(kelvin).expect("rate").1;
        let z = stiff.mean / stiff.spread;
        let expected = super::SOFT_LOSS * (super::UNTOUCHED - z).clamp(0.0, 1.0);
        assert_eq!(stiff.soft, 0.0);
        assert!((soft.soft - expected).abs() < 1.0e-12, "{kelvin}: {soft:?}");
        assert!(
            (soft.shift - stiff.shift).abs() < 1.0e-5,
            "{kelvin}: {soft:?}"
        );
        let wider = soft.rest.total() - stiff.rest.total();
        assert!((wider - expected).abs() < 1.0e-5, "{kelvin}: {wider}");
    }
}

#[test]
fn an_integral_without_a_warmer_orbit_says_so() {
    let mut wells = Wells::new(200.0);
    let threshold = Threshold {
        beta_c: 1.0 / (KB_DEFAULT * 340.71),
        barrier: wells.at(0.0)[0],
        frequencies: vec![],
        half_rotations: 0.0,
    };
    let own = wells.rate(60.0).expect("rate").0;
    let found = threshold
        .energies(&own, Reach::Gaussian, None, |ratio| {
            if ratio < own.ratio {
                return Err(SiError::runtime("no such orbit"));
            }
            Ok(OwnOrbit { ratio, ..own })
        })
        .expect("a normal distribution");
    assert_eq!(found.refusal.as_deref(), Some("no such orbit"));
    assert!(found.shift.is_finite());
}

/// Orbits of two branches have no common curve, and the fit says so.
#[test]
fn orbits_that_jump_are_refused() {
    let mut wells = Wells::new(0.0);
    let mut orbits: Vec<OwnOrbit> = [120.0, 100.0, 80.0, 60.0]
        .iter()
        .map(|kelvin| wells.rate_for(Reach::Gaussian, *kelvin).expect("rate").0)
        .collect();
    let band = Band::through(&orbits, None).expect("one branch");
    assert!(band.miss < 0.01, "{}", band.miss);
    orbits[3].ln_a += 0.1;
    let reason = Band::through(&orbits, None).err().expect("two branches");
    assert!(reason.to_string().contains("one smooth curve"), "{reason}");
}

/// The fit through all seven orbits turned beyond the level here.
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

/// Energies with a normal distribution `z` spreads above the reactant level lose the
/// part below it.
#[test]
fn known_energies_below_the_level_are_left_out() {
    let threshold = Threshold {
        beta_c: 900.0,
        barrier: 0.02,
        frequencies: vec![0.004, 0.006],
        half_rotations: 1.5,
    };
    let (beta, spread, width) = (2000.0, 1e-3, 2e-5);
    let of = |z: f64| {
        let shares = (-600..=600)
            .map(|i| {
                let away = f64::from(i) * width;
                let energy = z * spread + away - threshold.above_level(beta);
                (energy, (-0.5 * (away / spread).powi(2)).exp())
            })
            .collect();
        Spectrum { width, shares }
    };
    for (z, part) in [(1.0, 1.0), (2.0, 1.0), (2.5, 0.5)] {
        let known = of(z);
        assert!(threshold.is_near(&known, beta));
        let energies = threshold.of_spectrum(&known, beta, None).expect("energies");
        assert!((energies.mean / spread - z).abs() < 1e-6);
        assert!((energies.spread / spread - 1.0).abs() < 1e-3);
        let expected = part * ln_share(z).expect("a share");
        assert!(
            (energies.shift - expected).abs() < 1e-3,
            "{}",
            energies.shift
        );
        assert!(energies.rest.threshold > 0.0);
    }
    let far = of(3.5);
    assert!(!threshold.is_near(&far, beta));
    let energies = threshold.of_spectrum(&far, beta, None).expect("energies");
    assert_eq!((energies.shift, energies.rest), (0.0, Rest::default()));
}
