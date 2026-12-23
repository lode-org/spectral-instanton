//! CODATA 2018 constants, pinned as bit patterns.
//!
//! The six values are those of `rgpot::units` in `CppCore/rgpot/units.hpp` of
//! `rgpot` 3.8.0, the release that `Cargo.toml` names for `rgpot-core`. They
//! are checked in so that a build needs no C++ compiler and no header lookup;
//! the test below holds each bit pattern to the decimal literal that header
//! states.
//!
//! `DALTON_IN_ELECTRON_MASSES` and `ATOMIC_UNIT_OF_TIME_S` are not exported
//! by `rgpot` 3.8.0.

/// Bohr radius in angstrom, `0.529177210903`.
pub const BOHR_TO_ANGSTROM: f64 = f64::from_bits(0x3fe0ef050bd3bd7a);
/// `1 / BOHR_TO_ANGSTROM`.
pub const ANGSTROM_TO_BOHR: f64 = f64::from_bits(0x3ffe3c5175faa1ce);
/// Hartree in electronvolt, `27.211386245988`.
pub const HARTREE_TO_EV: f64 = f64::from_bits(0x403b361d68b557b9);
/// `1 / HARTREE_TO_EV`.
pub const EV_TO_HARTREE: f64 = f64::from_bits(0x3fa2d0cea1ca09c4);
/// Boltzmann constant in Hartree per kelvin, `3.1668115634556e-6`.
pub const KB_HARTREE: f64 = f64::from_bits(0x3eca90ad11890cbc);
/// Boltzmann constant in electronvolt per kelvin, `8.617333262e-5`.
pub const KB_EV: f64 = f64::from_bits(0x3f1696fe94e12d2c);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_the_pinned_rgpot_units_header_literals() {
        assert_eq!(BOHR_TO_ANGSTROM.to_bits(), 0.529177210903_f64.to_bits());
        assert_eq!(HARTREE_TO_EV.to_bits(), 27.211386245988_f64.to_bits());
        assert_eq!(KB_HARTREE.to_bits(), 3.1668115634556e-6_f64.to_bits());
        assert_eq!(KB_EV.to_bits(), 8.617333262e-5_f64.to_bits());
        assert_eq!(ANGSTROM_TO_BOHR, 1.0 / BOHR_TO_ANGSTROM);
        assert_eq!(EV_TO_HARTREE, 1.0 / HARTREE_TO_EV);
    }
}
