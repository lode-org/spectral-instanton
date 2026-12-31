# Vendored potential sources

These two files match i-PI 3.3.1 with trailing whitespace stripped and one number changed.

- `ch52008.f` — `drivers/f90/pes/ch52008.f`
- `utility.f` — `drivers/f90/pes/utility.f`

The number is the unit of the gradient in `ch52008.f`. i-PI has `0.0201723`, which is rounded. The units of the energy and of the lengths give `0.03812 * 0.52918 = 0.0201723416`, and the file here has that value. The gradient is then the slope of the energy. With the rounded unit it was too small by 2.06e-6 of itself.

## Is my library too old?

A `libcbe.so` built before 27 December 2026 still has the rounded unit. Nothing warns of it, because its energies are right. One test compares the forces with the slope of the energy at one point. Run it on your library from `crates/spectral-instanton`:

```sh
SPECTRAL_INSTANTON_CBE_LIB=/path/to/libcbe.so \
    cargo test --release --features cbe-surface --lib the_cbe_gradient_is_the_slope
```

An old library fails with `the gradient is off by 2.06e-6 of itself`. Build it again then. Without the variable, the test checks the library that the feature builds.

Upstream tree: <https://github.com/i-pi/i-pi/tree/v3.3.1>

The files here use the MIT option in i-PI 3.3.1. See `license_MIT.txt` here and `licenses/LICENSE.md` in the upstream tree.

`ch52008.f` is the CH4+H potential of Corchado, Bravo, and Espinosa-García, J. Chem. Phys. 130, 184314 (2009), as interfaced by POTLIB inside i-PI. `utility.f` is the POTLIB coordinate and unit helper that potential calls.
