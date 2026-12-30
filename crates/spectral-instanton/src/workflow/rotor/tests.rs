use super::*;
use crate::state_count;

const H: f64 = 1.007_825_03 * AMU;
const D: f64 = 2.014_101_78 * AMU;

/// Two atoms with `βB = y` at `β = 1`.
fn two(masses: [f64; 2], y: f64) -> (Vec<f64>, Vec<f64>) {
    let reduced = masses[0] * masses[1] / (masses[0] + masses[1]);
    let r = (0.5 / (y * reduced)).sqrt();
    (
        vec![0.0, 0.0, 0.0, 0.0, 0.0, r],
        masses.iter().flat_map(|mass| [*mass; 3]).collect(),
    )
}

/// `ln` over the classical value at `βB = y`.
fn found(masses: [f64; 2], spin: NuclearSpin, y: f64) -> f64 {
    let gas = EqualPair::of(&["H", "H"], &masses).map(|pair| (pair, spin));
    let (x, masses) = two(masses, y);
    SpeciesRotor::new(&x, &masses, true, gas, RotationModel::Quantum)
        .unwrap()
        .ln_over_classical(1.0)
}

/// References from `scripts/rate_constant_mpmath.py`.
#[test]
fn two_atoms_have_the_sums_over_their_levels() {
    use NuclearSpin::{Equilibrium, Normal, Ortho, Para};
    let hot = 0.003_334_447_276_769_462_7;
    let references = [
        (0.01, [hot; 5], [hot; 4]),
        (
            0.3,
            [
                0.101_086_090_455_519_27,
                0.099_752_910_129_043_402,
                0.099_758_193_067_667_199,
                0.103_736_606_975_603_35,
                0.098_428_530_023_472_218,
            ],
            [
                0.101_964_115_516_396_28,
                0.101_970_376_773_924_69,
                0.098_428_530_023_472_218,
                0.103_736_606_975_603_35,
            ],
        ),
        (
            1.5,
            [
                0.545_208_233_553_873_27,
                -0.563_650_775_375_234,
                0.082_985_209_454_677_374,
                1.099_229_147_392_915_4,
                -0.802_774_708_891_954_18,
            ],
            [
                0.034_598_247_351_496_434,
                0.765_744_738_570_449_24,
                -0.802_774_708_891_954_18,
                1.099_229_147_392_915_4,
            ],
        ),
        (
            40.0,
            [
                3.688_879_454_113_936_3,
                -74.231_679_004_206_228,
                2.995_732_273_553_991,
                4.382_026_634_673_881_6,
                -74.519_361_076_658_009,
            ],
            [
                -73.420_748_787_989_899,
                3.976_561_526_565_717_2,
                -74.519_361_076_658_009,
                4.382_026_634_673_881_6,
            ],
        ),
    ];
    for (y, [every, h2 @ ..], d2) in references {
        // HD has no weights, whatever the gas.
        let mut checks = vec![([H, D], Normal, every)];
        for (i, spin) in [Normal, Equilibrium, Para, Ortho].into_iter().enumerate() {
            checks.push(([H, H], spin, h2[i]));
            checks.push(([D, D], spin, d2[i]));
        }
        for (masses, spin, reference) in checks {
            let value = found(masses, spin, y);
            assert!(
                (value - reference).abs() < 1.0e-13 * (1.0 + reference.abs()),
                "{masses:?} {spin:?} at {y}: {value:.17}, reference {reference:.17}"
            );
        }
    }
}

#[test]
fn a_cold_gas_stays_finite() {
    for spin in [
        NuclearSpin::Normal,
        NuclearSpin::Equilibrium,
        NuclearSpin::Ortho,
    ] {
        let value = found([H, H], spin, 5.0e3);
        assert!(value.is_finite(), "{spin:?}: {value}");
    }
}

#[test]
fn only_two_equal_nuclei_of_hydrogen_have_ortho_and_para() {
    let isotope = |symbols: &[&str], masses: &[f64]| {
        EqualPair::of(symbols, masses).map(|pair| (pair.isotope, pair.ratio()))
    };
    let t = 3.016_049 * AMU;
    assert_eq!(isotope(&["H", "H"], &[H, H]), Some(("H2", "3 to 1")));
    assert_eq!(isotope(&["H", "H"], &[AMU, AMU]), Some(("H2", "3 to 1")));
    assert_eq!(isotope(&["H", "H"], &[D, D]), Some(("D2", "2 to 1")));
    assert_eq!(isotope(&["D", "D"], &[D, D]), Some(("D2", "2 to 1")));
    assert_eq!(isotope(&["T", "T"], &[t, t]), Some(("T2", "3 to 1")));
    for (symbols, masses) in [
        (&["H", "H"][..], &[H, D][..]),
        (&["H", "D"], &[H, D]),
        (&["N", "N"], &[14.0 * AMU, 14.0 * AMU]),
        (&["H"], &[H]),
        (&["H", "H", "H"], &[H, H, H]),
    ] {
        assert_eq!(isotope(symbols, masses), None, "{symbols:?}");
    }
}

/// Water, a light asymmetric top, against the sum over its levels.
#[test]
fn a_bent_molecule_has_its_first_quantum_correction() {
    const WAVENUMBER: f64 = 219_474.631_363_2;
    let (r, half) = (1.8088, 52.26_f64.to_radians());
    let x = [
        0.0,
        0.0,
        0.0,
        r * half.sin(),
        0.0,
        r * half.cos(),
        -r * half.sin(),
        0.0,
        r * half.cos(),
    ];
    let masses: Vec<f64> = [15.994_915 * AMU, H, H]
        .iter()
        .flat_map(|mass| [*mass; 3])
        .collect();
    let rotor = SpeciesRotor::new(&x, &masses, false, None, RotationModel::Quantum).unwrap();
    let levels = state_count::Rotor::of_atoms(&x, &masses).unwrap();
    let mut moments = spectral::principal_inertia(&x, &masses).unwrap().moments;
    moments.sort_by(f64::total_cmp);
    let axes: Vec<f64> = moments.iter().map(|own| 0.5 / own * WAVENUMBER).collect();
    assert!(
        (axes[0] - 27.9).abs() < 1.0 && (axes[2] - 9.3).abs() < 0.3,
        "{axes:?}"
    );
    for (kelvin, limit) in [
        (300.0, 2.0e-4),
        (200.0, 3.0e-4),
        (100.0, 1.0e-3),
        (60.0, 2.5e-3),
    ] {
        let beta = 1.0 / (crate::KB_DEFAULT * kelvin);
        let mut sum = 0.0;
        for momentum in 0..45 {
            let weight = f64::from(2 * momentum + 1);
            let part = levels.levels(momentum).unwrap();
            sum += weight * part.iter().map(|level| (-beta * level).exp()).sum::<f64>();
        }
        let classical = 0.5
            * (std::f64::consts::PI.ln()
                + moments
                    .iter()
                    .map(|own| (2.0 * own / beta).ln())
                    .sum::<f64>());
        let exact = sum.ln() - classical;
        let value = rotor.ln_over_classical(beta);
        assert!(
            exact > 0.0148 && (value - exact).abs() < limit,
            "{kelvin} K: {value:.5}, levels {exact:.5}"
        );
    }
}

/// The correction of an almost straight molecule goes over to that of a straight one.
#[test]
fn a_molecule_that_is_almost_straight_has_the_correction_of_a_straight_one() {
    let masses: Vec<f64> = [H, 12.0 * AMU, 14.003 * AMU]
        .iter()
        .flat_map(|mass| [*mass; 3])
        .collect();
    let at = |off: f64, linear: bool| {
        let x = [0.0, 0.0, -2.0, off, 0.0, 0.0, 0.0, 0.0, 2.2];
        SpeciesRotor::new(&x, &masses, linear, None, RotationModel::Quantum).unwrap()
    };
    let beta = 1.0 / (crate::KB_DEFAULT * 200.0);
    let straight = at(0.0, true);
    for off in [1.0e-2, 1.0e-3] {
        let change = at(off, false).ln_over_classical(beta) - straight.first_order(beta);
        assert!(change.abs() < 1.0e-6, "{off}: {change:e}");
    }
    assert!((straight.ln_over_classical(beta) - straight.first_order(beta)).abs() < 1.0e-5);
}

#[test]
fn classical_rotors_and_atoms_have_no_correction() {
    let (x, masses) = two([H, H], 0.4);
    let gas = EqualPair::of(&["H", "H"], &[H, H]).map(|pair| (pair, NuclearSpin::Normal));
    let rotor = SpeciesRotor::new(&x, &masses, true, gas, RotationModel::Classical).unwrap();
    assert_eq!(rotor.ln_over_classical(1.0), 0.0);
    assert_eq!(rotor.count(), Some(RotationCount::Classical));
    assert!(rotor.odd_part(1.0).is_none() && rotor.gas().is_none());
    let atom = SpeciesRotor::new(&[0.0; 3], &[H; 3], false, None, RotationModel::Quantum).unwrap();
    assert_eq!((atom.ln_over_classical(1.0), atom.count()), (0.0, None));
}

#[test]
fn the_share_of_the_odd_levels_belongs_to_the_gas() {
    let part = |mass: f64, spin, y: f64| {
        let pair = EqualPair::of(&["H", "H"], &[mass; 2]).unwrap();
        let (x, masses) = two([mass; 2], y);
        SpeciesRotor::new(
            &x,
            &masses,
            true,
            Some((pair, spin)),
            RotationModel::Quantum,
        )
        .unwrap()
        .odd_part(1.0)
    };
    use NuclearSpin::{Equilibrium, Normal, Ortho, Para};
    assert_eq!(part(H, Para, 0.5), None);
    assert_eq!(part(D, Ortho, 0.5), None);
    for (mass, spin, y, share) in [
        (H, Ortho, 0.5, 1.0),
        (D, Para, 0.5, 1.0),
        (H, Equilibrium, 0.5, 0.75),
        (D, Equilibrium, 0.5, 1.0 / 3.0),
        (H, Normal, 1.0e-3, 0.75),
        (D, Normal, 1.0e-3, 1.0 / 3.0),
        // Σe = 1 and Σo = 3 e^{-2y} in the cold.
        (H, Normal, 5.0, 1.0 / (1.0 + (-10.0_f64).exp())),
    ] {
        let (above, found) = part(mass, spin, y).unwrap();
        assert!((above / (2.0 * y) - 1.0).abs() < 1.0e-12);
        assert!((found - share).abs() < 1.0e-6, "{spin:?} at {y}: {found}");
    }
}
