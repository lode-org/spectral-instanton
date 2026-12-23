# generic-pes-rate

Finite-bead ring-polymer instanton rates for a potential that the caller
supplies. It is the bead-space companion of the
[`spectral-instanton`](../spectral-instanton) crate in the same repository:
the instanton is a ring of beads optimised on the ring action, not the
cosine spectral orbit, and the fluctuation factor is the ring-polymer
determinant at the same bead count and `β`.

## Building

The crate needs a Rust toolchain (1.89 or newer) and network access on the
first build for the dependencies from crates.io. It needs no system LAPACK, no
C++ compiler and no other checkout: the Boltzmann constant it uses is
pinned in `src/rate.rs`.

```sh
cd crates/generic-pes-rate
cargo build --release
cargo test --release
```

Run the tests with `--release`. Two validation tests in `tests/validate.rs`
work on matrices of order 762 and take minutes even when optimised.

## Using it

Implement `Pes` for the surface. `evaluate(x, n_geom, n_dof, deriv)`
receives `n_geom` geometries of `n_dof` coordinates in row-major order and
returns a `PesOut`: the energy of each geometry and, for `deriv >= 1` and
`deriv >= 2`, the gradient `dV/dx` (not the force) and the Cartesian
Hessian. Coordinates are in bohr, energies in hartree and masses in
electron masses; `masses_from_dalton` converts from dalton.

`rate(pes, saddle, minima, temperatures, frame)` is the one-call entry
point. `saddle` and each entry of `minima` are a `Station` (coordinates
and masses), temperatures are in kelvin and must be finite and positive,
and `frame` says which rigid modes to remove: `RigidFrame::Internal` for model
coordinates, `RigidFrame::Molecule { linear }` for a free molecule, or
`RigidFrame::Periodic` (translations only) for a periodic cell. The saddle must be index
one and every minimum index zero, otherwise the call is refused. It
returns one `RatePoint` per temperature with `log_kappa`, an
uncertainty, the regime (`"above"` or `"below"` the crossover), the cosine
count of the warm start and whether the value is certified; a temperature
that could not be scored carries its error instead of a value.

The lower-level pieces are public as well: `cosine_warm_start`,
`refine_index1` and `continue_beta` build and continue a stationary ring,
`barrier_factor` and `rate_from_well` score it, and the `logdet_*` and
`dense_logabs` functions evaluate the cyclic block determinants.
`API.md` describes the refinement and scoring rules, and `THEORY.md` the
formulas.

Run `cargo doc --open` for the full API reference.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
