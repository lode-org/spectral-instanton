//! Rates of cold reactants from their levels, against the exact ones.

use super::super::growth::graded;
use super::super::levels::{level_sum, LevelSum};
use super::super::model::Reduced;
use super::super::*;
use super::predissociation::{curves, hydride, DEUTERIUM, KELVIN, WAVENUMBER};

fn double_well(beta: f64) -> ZarotiadisDoubleHarmonic {
    ZarotiadisDoubleHarmonic {
        x0: 3.104502378738271,
        beta,
        ..ZarotiadisDoubleHarmonic::paper_default()
    }
}

fn rate(model: &dyn GeneralizedNaModel, beta: f64, coupling: f64) -> GeneralizedNaRate {
    any_coupling_na_rate(model, beta, coupling, &GeneralizedLobattoOptions::default()).unwrap()
}

/// The sum over the levels at any coupling, also where [`any_coupling_na_rate`] refuses it.
fn alone(model: &dyn GeneralizedNaModel, beta: f64, coupling: f64) -> GeneralizedNaRate {
    let system = Reduced::new(model, beta, coupling).unwrap();
    let sum = level_sum(&system, &graded().unwrap()).unwrap();
    sum.rate(&system, None).unwrap()
}

/// The integral over the energy of the path was 0.73 times the exact rate.
#[test]
fn a_cold_double_well_has_its_exact_rate() {
    let (beta, coupling) = (10.49242126371359, 0.0958687922938638);
    let model = double_well(beta);
    let found = rate(&model, beta, coupling);
    let options = ExactScatteringOptions::default();
    let exact = exact_two_channel_scattering_rate(&model, coupling, &options).unwrap();
    let ratio = found.rate_zr / exact;
    assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
    assert_eq!(found.way(), RateWay::Levels);
    assert!(found.path_energy().unwrap() < LEAST_ENERGY_RATIO);
}

/// The coupling pulls levels of the open reactant below its edge, and they carry the rate. Without
/// them it was 0.012 times the exact one at the larger coupling.
#[test]
fn the_levels_below_the_edge_of_an_open_reactant_count() {
    let beta = 12.0;
    let model = ZarotiadisDoubleHarmonic {
        beta,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    for coupling in [3.0, 6.0] {
        let found = alone(&model, beta, coupling);
        let options = ExactFluxSideOptions::default();
        let exact = projected_two_channel_flux_side_rate(&model, coupling, &options).unwrap();
        let ratio = found.rate_zr / exact.rate_zr;
        let error = found.theory_error + exact.error();
        assert!((ratio - 1.0).abs() < 0.2, "{coupling}: {ratio}");
        assert!(
            (1.0 / ratio - 1.0).abs() < error,
            "{coupling}: {ratio} {error}"
        );
    }
}

/// At 150 K the path has 0.76 times the exact rate, which is one of level widths too, but on the
/// coupled surfaces and without a barrier.
#[test]
fn a_cold_bond_has_its_exact_rate() {
    let model = hydride(DEUTERIUM);
    let beta = 1.0 / (150.0 * KELVIN);
    for coupling in [100.0, 300.0, 600.0].map(|value| value * WAVENUMBER) {
        let found = rate(&model, beta, coupling);
        let exact = predissociation_width_rate(&model, beta, coupling).unwrap();
        let ratio = found.rate_zr / exact.rate_zr;
        assert!((ratio - 1.0).abs() < 0.05, "{coupling}: {ratio}");
        assert!(
            (1.0 / ratio - 1.0).abs() < found.theory_error,
            "{coupling}: {ratio}"
        );
        assert_eq!(found.way(), RateWay::Levels);
        assert!(found.levels.unwrap() < 1.2, "{found:?}");
    }
}

/// The strong coupling leaves a barrier that is lower than the zero-point energy of the well, so
/// that a large part of the reaction goes over it.
#[test]
fn a_well_with_a_low_barrier_has_its_exact_rate() {
    let (beta, coupling, projected) = (2.1397994437546313, 5.815636590785761, 7.7163e-6);
    let model = ZarotiadisDoubleHarmonic {
        x0: 4.535299400510056,
        ..double_well(beta)
    };
    let found = alone(&model, beta, coupling);
    let ratio = found.rate_zr / projected;
    assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
    assert!(
        (1.0 / ratio - 1.0).abs() < found.theory_error,
        "{ratio}: {found:?}"
    );
    assert_eq!(found.way(), RateWay::Levels);
}

/// The wells of the model, or a product that lies `lower` or is steeper by `stretch`.
struct AlmostEqual {
    wells: ZarotiadisDoubleHarmonic,
    lower: f64,
    stretch: f64,
}

impl GeneralizedNaModel for AlmostEqual {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        self.wells.v0_jet(x)
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        let (v, dv, ddv) = self.wells.v1_jet(x);
        let force = (1.0 + self.stretch).powi(2);
        (force * v - self.lower, force * dv, force * ddv)
    }

    fn mass(&self) -> f64 {
        self.wells.mass()
    }

    fn hbar(&self) -> f64 {
        self.wells.hbar()
    }

    fn x_reactant_guess(&self) -> f64 {
        self.wells.x_reactant_guess()
    }

    fn x_product_guess(&self) -> f64 {
        self.wells.x_product_guess()
    }
}

/// Equal wells keep the sum over the levels above [`LARGEST_LEVEL_COUPLING`]. An offset of 0.01
/// quanta or a frequency that is 1 % higher is enough to lose it, and the model has no other rate
/// here.
#[test]
fn only_equal_wells_have_the_sum_over_the_levels_at_a_strong_coupling() {
    let wells = ZarotiadisDoubleHarmonic::paper_default();
    let options = GeneralizedLobattoOptions::default();
    assert_eq!(rate(&wells, 6.0, 6.8).way(), RateWay::Levels);
    for (lower, stretch) in [(0.01, 0.0), (0.0, 0.01)] {
        let model = AlmostEqual {
            wells,
            lower,
            stretch,
        };
        assert_eq!(rate(&model, 8.0, 1.9).way(), RateWay::Levels);
        let error = any_coupling_na_rate(&model, 6.0, 6.8, &options).unwrap_err();
        assert!(
            matches!(error, GeneralizedNaRefusal::StrongLevels { .. }),
            "{error}"
        );
        let reason = error.to_string();
        for part in ["is 6.80 vibrational quanta", "above 2.0"] {
            assert!(reason.contains(part), "{reason}");
        }
    }
}

/// A path that needs no levels is not compared with a sum that is refused.
#[test]
fn a_sum_over_the_levels_that_is_too_strong_leaves_the_error_of_a_path() {
    let wells = ZarotiadisDoubleHarmonic::paper_default();
    let model = AlmostEqual {
        wells,
        lower: 0.01,
        stretch: 0.0,
    };
    let compared = |model: &dyn GeneralizedNaModel, delta: f64| {
        let found = rate(model, 6.5, delta);
        assert_eq!(found.way(), RateWay::Growth, "{found:?}");
        found.other_way == Some(RateWay::Levels)
    };
    assert!(compared(&wells, 2.1));
    assert!(compared(&model, 1.9));
    assert!(!compared(&model, 2.1));
}

/// A well, its bias, the inverse temperature, the coupling and the exact rate from complex scaling.
/// The lowest level lies at the crossing.
const AT_THE_CROSSING: [[f64; 5]; 4] = [
    [2.201685, 5.202708, 13.000536, 0.459969, 1.96996e-4],
    [2.235293, 5.312089, 4.503154, 0.343225, 4.10174e-3],
    [2.041153, 4.120383, 14.6539, 0.384624, 5.80926e-5],
    [1.708178, 3.072543, 2.913709, 0.330602, 1.80159e-2],
];

/// Second-order energies and widths gave 1.4 times the exact rate for the first one.
#[test]
fn a_level_at_the_crossing_has_its_exact_rate() {
    for [x0, bias, beta, coupling, exact] in AT_THE_CROSSING {
        let model = BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0,
            bias,
        };
        let found = rate_of_the_levels(&model, beta, coupling);
        assert!(
            (found.0 / exact - 1.0).abs() < 0.02,
            "{x0}: {found:?} {exact}"
        );
    }
}

/// Rate of the sum over the levels alone, and its error.
fn rate_of_the_levels(model: &dyn GeneralizedNaModel, beta: f64, coupling: f64) -> (f64, f64) {
    let system = Reduced::new(model, beta, coupling).unwrap();
    let sum = level_sum(&system, &graded().unwrap()).unwrap();
    ((sum.ln_rate - system.time.ln()).exp(), sum.error())
}

/// Bonds with a coupling of several quanta: the depth, the end, height, distance and steepness of
/// the repulsive curve, the inverse temperature, the coupling, and the exact rate from complex
/// scaling with at most one decay in each vibration and with the sum of the widths.
const STRONG: [[f64; 9]; 7] = [
    [
        22.056031, -0.736657, 5.038434, 3.807100, 1.522220, 4.258039, 8.603554, 8.2103e-03,
        1.1532e-02,
    ],
    [
        24.518730, -2.277806, 7.233475, 4.111100, 1.316385, 3.054798, 9.911339, 1.0936e-02,
        1.9403e-02,
    ],
    [
        9.278589, -2.321683, 6.021739, 4.182000, 1.235067, 5.368302, 7.400112, 2.6080e-03,
        3.2872e-03,
    ],
    [
        24.220573, -2.535069, 6.893007, 3.782100, 1.726502, 3.261757, 8.715876, 3.3736e-03,
        4.9587e-03,
    ],
    [
        22.918032, -1.212080, 6.388074, 4.286800, 1.212744, 0.819215, 8.248195, 9.1450e-02,
        4.7856e-01,
    ],
    [
        11.090699, -2.425104, 5.126253, 3.142900, 1.013955, 5.197587, 4.704256, 5.0745e-02,
        1.0469e-01,
    ],
    [
        11.176704, -0.149078, 4.350495, 4.372000, 1.089763, 2.257837, 7.270399, 3.3033e-02,
        9.4703e-02,
    ],
];

/// Second-order energies and widths gave 1.4 to 2.7 times the sum of the widths.
#[test]
fn a_strong_coupling_keeps_the_rate_of_a_bond() {
    for [depth, asymptote, height, distance, steepness, beta, coupling, least, most] in STRONG {
        let bound = BoundCurve {
            depth,
            position: 10.0,
            steepness: depth.sqrt().recip(),
            quadratic: 0.0,
        };
        let repulsive = RepulsiveCurve {
            asymptote,
            height,
            position: 10.0 + distance,
            steepness,
            quadratic: 0.0,
        };
        let model = Predissociation::new(1.0, 1.0, bound, repulsive).unwrap();
        let (found, error) = rate_of_the_levels(&model, beta, coupling);
        let off = (least / found).ln().max((found / most).ln());
        let what = format!("{depth}: {found} {error} {least} {most}");
        assert!(off < 0.02, "{what}");
        // With more than one decay in a vibration the sum of the widths is no rate.
        if most < 2.0 * least {
            let far = (found / least).ln().max((most / found).ln());
            assert!(far < error, "{what}");
        }
    }
}

/// Second-order energies and widths gave 0.65 times the least exact rate with an error of 0.31. What
/// may come from above the dissociation is in the error now.
#[test]
fn a_molecule_close_to_its_dissociation_has_a_large_error() {
    let (bound, repulsive) = curves();
    let repulsive = RepulsiveCurve {
        height: 0.021457685441730708,
        position: 3.222837526901659,
        ..repulsive
    };
    let model = Predissociation::new(2823.0544462264543, 1.0, bound, repulsive).unwrap();
    let (found, error) = rate_of_the_levels(&model, 741.7799945748876, 0.012445468720869105);
    // From complex scaling, as for the bonds above.
    let [least, most] = [8.442e-5, 1.2408e-4];
    assert!((least / found).ln() < 0.25, "{found}");
    assert!(
        (most / found).ln() < error && error < 1.0,
        "{found} {error}"
    );
}

/// A given position of the surface asks for the rate of this surface.
#[test]
fn a_given_surface_keeps_its_own_rate() {
    let (beta, coupling) = (10.49242126371359, 1e-3);
    let model = double_well(beta);
    let options = GeneralizedLobattoOptions {
        xa_grid: vec![0.0],
        ..GeneralizedLobattoOptions::default()
    };
    let found = any_coupling_na_rate(&model, beta, coupling, &options).unwrap();
    let alone = lobatto_generalized_na_rate(&model, beta, coupling, &options).unwrap();
    assert_eq!(found.rate_zr, alone.rate_zr);
    assert_eq!(found.way(), RateWay::Surface);
}

/// A harmonic well and a higher one that levels off above the crossing, but below the highest
/// level that counts, so that it is open.
struct LevelsOff {
    higher_reacts: bool,
}

type Jet = (f64, f64, f64);

impl LevelsOff {
    fn low(x: f64) -> Jet {
        let d = x + 3.0;
        (0.5 * d * d, d, 1.0)
    }

    fn high(x: f64) -> Jet {
        let (depth, steepness) = (9.0, 0.3);
        let e = (-steepness * (x - 2.5)).exp();
        let slope = 2.0 * depth * steepness * e;
        (
            1.0 + depth * (1.0 - e).powi(2),
            slope * (1.0 - e),
            slope * steepness * (2.0 * e - 1.0),
        )
    }

    fn mirrored(jet: fn(f64) -> Jet, x: f64) -> Jet {
        let (value, slope, curvature) = jet(-x);
        (value, -slope, curvature)
    }
}

impl GeneralizedNaModel for LevelsOff {
    fn v0_jet(&self, x: f64) -> Jet {
        if self.higher_reacts {
            Self::mirrored(Self::high, x)
        } else {
            Self::low(x)
        }
    }

    fn v1_jet(&self, x: f64) -> Jet {
        if self.higher_reacts {
            Self::mirrored(Self::low, x)
        } else {
            Self::high(x)
        }
    }

    fn mass(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn x_reactant_guess(&self) -> f64 {
        if self.higher_reacts {
            -2.5
        } else {
            -3.0
        }
    }

    fn x_product_guess(&self) -> f64 {
        -Self {
            higher_reacts: !self.higher_reacts,
        }
        .x_reactant_guess()
    }
}

/// Both directions have the same rate, and the one from the lower well is computed backwards.
#[test]
fn an_open_well_has_its_own_gap_in_both_directions() {
    let (beta, rule) = (5.0, graded().unwrap());
    for coupling in [0.5, 2.0] {
        let [forward, backward] = [true, false].map(|higher_reacts| {
            let model = LevelsOff { higher_reacts };
            level_sum(&Reduced::new(&model, beta, coupling).unwrap(), &rule).unwrap()
        });
        assert!(forward.order_errors[1] > 0.0, "{forward:?}");
        for value in [
            |sum: &LevelSum| sum.ln_rate.exp(),
            |sum: &LevelSum| sum.growth,
            |sum: &LevelSum| sum.order_errors.iter().sum::<f64>(),
        ] {
            let ratio = value(&backward) / value(&forward);
            assert!(
                (ratio - 1.0).abs() < 1e-6,
                "{ratio}: {forward:?} {backward:?}"
            );
        }
    }
}

/// The levels are near the top in both, and their rates are known all the same. The sum of all
/// parts was 0.33 and 0.17.
#[test]
fn levels_near_the_top_with_one_rate_have_a_small_error() {
    let beta = 3.8959698022872513;
    let well = ZarotiadisDoubleHarmonic {
        x0: 3.5320579997513666,
        beta,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let found = rate(&well, beta, 3.2901610065023807);
    assert_eq!(found.way(), RateWay::Levels);
    assert!(found.other_counts.is_none());
    assert!((0.1..0.2).contains(&found.theory_error), "{found:?}");

    let (bound, repulsive) = curves();
    let repulsive = RepulsiveCurve {
        height: 0.021187545129565118,
        position: 3.184112720588955,
        ..repulsive
    };
    let bond = Predissociation::new(2414.794252006014, 1.0, bound, repulsive).unwrap();
    let found = rate(&bond, 1161.3405664847883, 0.0037655580080345093);
    let [fewer, more] = found.other_counts.unwrap();
    assert!(more - fewer > 0.03 && more - fewer < 0.05, "{found:?}");
    assert!(
        found.theory_error > more - fewer && found.theory_error < 0.08,
        "{found:?}"
    );
}
