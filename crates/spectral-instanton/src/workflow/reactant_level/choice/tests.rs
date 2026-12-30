use super::*;

const COMPLEX_AT: f64 = 0.010;
const TOP: Top = Top {
    energy: 0.020,
    rotations: 2.0,
};

fn taken(free: f64, bar: f64, of_products: bool, ridge: bool) -> Level {
    let end = PathEnd {
        level_hartree: COMPLEX_AT,
        level_bar_hartree: (!ridge).then_some(1.0e-5),
        free_rotations: 0.5,
        well: true,
        separate: false,
    };
    let free = Ok(FreeLevel { energy: free, bar });
    of_complex(&end, free, TOP, of_products)
}

#[test]
fn two_molecules_below_the_top_count_and_a_stronger_complex_keeps_its_level() {
    let below = taken(0.015, 1.0e-7, false, false);
    assert_eq!(below.energy, 0.015);
    // Never better than a wavenumber.
    assert_eq!(below.bar, Some(LEAST_BAR));
    assert_eq!((below.free_rotations, below.bound), (Some(2.0), false));
    let choice = below.choice.expect("a choice");
    assert_eq!(choice.taken, REACTANTS);
    assert_eq!(choice.complex_level_hartree, COMPLEX_AT);
    assert!(
        choice.text.contains("1097 cm^-1 below them"),
        "{}",
        choice.text
    );
    assert!(choice.text.contains("[rate_constant]"), "{}", choice.text);

    let above = taken(0.025, 1.0e-7, false, false);
    assert_eq!((above.energy, above.bar), (COMPLEX_AT, Some(1.0e-5)));
    assert_eq!((above.free_rotations, above.bound), (Some(0.5), true));
    let choice = above.choice.expect("a choice");
    assert_eq!(
        (choice.taken, choice.separate_level_hartree),
        (COMPLEX, 0.025)
    );
    assert!(choice.text.contains("[rate_constant]"), "{}", choice.text);
}

#[test]
fn a_level_within_its_error_of_the_top_is_undecided() {
    for free in [0.0199, 0.0201] {
        let level = taken(free, 2.0e-4, false, false);
        assert_eq!((level.energy, level.bar), (COMPLEX_AT, None));
        let text = level.unknown();
        for part in [&format!("{free:.8}"), "0.01000000", "[rate_constant]"] {
            assert!(text.contains(part), "{part}: {text}");
        }
        assert_eq!(level.choice.expect("a choice").taken, UNDECIDED);
    }
}

#[test]
fn a_ridge_has_the_level_of_the_free_molecules_and_none_of_its_own() {
    assert_eq!(taken(0.015, 1.0e-5, false, true).bar, Some(1.0e-5));
    let complex = taken(0.025, 1.0e-5, false, true);
    assert_eq!(complex.bar, None);
    assert!(complex.unknown().contains("ridge"));
}

#[test]
fn products_have_no_advice_for_the_reactants() {
    for free in [0.015, 0.020, 0.025] {
        let level = taken(free, 1.0e-5, true, false);
        assert!(level.of_products);
        let choice = level.choice.expect("a choice");
        assert!(!choice.text.contains("[rate_constant]"), "{}", choice.text);
        assert!(choice.text.contains("product"), "{}", choice.text);
    }
}

#[test]
fn molecules_that_cannot_be_taken_apart_leave_no_level() {
    let end = PathEnd {
        level_hartree: COMPLEX_AT,
        level_bar_hartree: Some(1.0e-5),
        free_rotations: 0.5,
        well: true,
        separate: false,
    };
    let level = of_complex(&end, Err(SiError::runtime("the energy jumps")), TOP, false);
    assert_eq!((level.bar, level.choice.is_none()), (None, true));
    let text = level.unknown();
    assert!(
        text.contains("the energy jumps") && text.contains("[rate_constant]"),
        "{text}"
    );
}
