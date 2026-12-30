use super::super::{ChirpMap, ColdMap, Orbit};
use super::{Band, Effort, Energies, Enough, Outside, OwnOrbit, Reach, Threshold};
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
        let solved = |_| true;
        let (own, energies, _) = self.rate_with(reach, kelvin, Enough::default(), solved)?;
        Ok((own, energies))
    }

    /// With the orbits that were asked for. Those at a `β/β_c` that is not `solved`
    /// are lost.
    #[allow(clippy::type_complexity)]
    fn rate_with(
        &mut self,
        reach: Reach,
        kelvin: f64,
        enough: Enough,
        solved: impl Fn(f64) -> bool,
    ) -> Result<(OwnOrbit, Energies, Vec<(f64, Effort)>), SiError> {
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
        let mut asked = Vec::new();
        let outside = outside.as_ref();
        let energies = threshold.energies(&own, reach, outside, enough, |ratio, effort| {
            asked.push((ratio, effort));
            if !solved(ratio) {
                return Err(SiError::runtime("no such orbit"));
            }
            solve(ratio)
        })?;
        Ok((own, energies, asked))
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
        .energies(
            &own,
            Reach::Gaussian,
            None,
            Enough::default(),
            |ratio, _| {
                if ratio < own.ratio {
                    return Err(SiError::runtime("no such orbit"));
                }
                Ok(OwnOrbit { ratio, ..own })
            },
        )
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

/// The two colder orbits of a rate at 60 K without wells, by `β/β_c`.
fn two_colder() -> (Energies, [f64; 2]) {
    let (own, both, asked) = Wells::new(0.0)
        .rate_with(Reach::SoftMode, 60.0, Enough::default(), |_| true)
        .expect("rate");
    let colder: Vec<_> = asked.iter().filter(|(at, _)| *at > own.ratio).collect();
    let [(nearer, Effort::Full), (further, Effort::Full)] = colder[..] else {
        panic!("{asked:?}");
    };
    assert!(nearer < further);
    (both, [*nearer, *further])
}

fn colder(
    reach: Reach,
    enough: Enough,
    solved: impl Fn(f64) -> bool,
) -> (Energies, Vec<(f64, Effort)>) {
    let found = Wells::new(0.0).rate_with(reach, 60.0, enough, solved);
    let (own, energies, mut asked) = found.expect("rate");
    asked.retain(|(at, _)| *at > own.ratio);
    (energies, asked)
}

#[test]
fn one_colder_orbit_is_used_where_it_leaves_little_open() {
    let (both, [nearer, further]) = two_colder();
    let enough = |one| Enough {
        none: None,
        one: Some(one),
    };
    let (one, asked) = colder(Reach::SoftMode, enough(1.0), |_| true);
    assert_eq!(asked, [(further, Effort::Light)]);
    assert!(!one.without_colder && !one.orbits_at.contains(&nearer));
    let change = (one.shift - both.shift).abs();
    assert!(0.0 < change && change < one.rest.orbits, "{both:?} {one:?}");

    // Just below what it leaves open the nearer one is needed too, and everything is
    // as with both.
    let (two, asked) = colder(Reach::SoftMode, enough(0.999 * one.rest.orbits), |_| true);
    let order = [
        (further, Effort::Light),
        (nearer, Effort::Full),
        (further, Effort::Full),
    ];
    assert_eq!(asked, order);
    assert_eq!(two.shift.to_bits(), both.shift.to_bits());
    assert_eq!(two.rest.orbits.to_bits(), both.rest.orbits.to_bits());
    assert_eq!(two.orbits_at, both.orbits_at);

    let (_, asked) = colder(Reach::Gaussian, enough(1.0), |_| true);
    assert_eq!(asked, [(nearer, Effort::Full), (further, Effort::Full)]);
}

#[test]
fn the_nearer_orbit_stands_in_for_a_further_one_that_is_lost() {
    let (_, [nearer, further]) = two_colder();
    let enough = Enough {
        none: None,
        one: Some(1.0),
    };
    let (energies, asked) = colder(Reach::SoftMode, enough, |ratio| ratio != further);
    let order = [
        (further, Effort::Light),
        (nearer, Effort::Full),
        (further, Effort::Full),
    ];
    assert_eq!(asked, order);
    assert_eq!(energies.orbits_at.last(), Some(&nearer));

    // Without the nearer one nothing more is spent on the further one.
    let (energies, asked) = colder(Reach::SoftMode, enough, |ratio| ratio < nearer);
    assert_eq!(asked, order[..2]);
    assert!(!energies.without_colder);
}

#[test]
fn no_colder_orbit_is_solved_where_the_rate_can_spare_it() {
    let (both, _) = two_colder();
    let enough = |none| Enough {
        none: Some(none),
        one: None,
    };
    let (none, asked) = colder(Reach::SoftMode, enough(10.0), |_| true);
    assert_eq!(asked, []);
    assert!(none.without_colder);
    let change = (none.shift - both.shift).abs();
    assert!(change < none.rest.orbits, "{both:?} {none:?}");

    let (two, asked) = colder(Reach::SoftMode, enough(0.999 * none.rest.orbits), |_| true);
    assert_eq!((asked.len(), two.without_colder), (2, false));
    assert_eq!(two.shift.to_bits(), both.shift.to_bits());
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
