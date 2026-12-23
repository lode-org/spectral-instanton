# generic-pes-rate

Instanton rates on a potential that the caller supplies. This is the small
companion of [`spectral-instanton`](../spectral-instanton) in the same
repository: it needs no LAPACK and no C++ compiler, and a surface is anything
that returns energies, gradients and Hessians.

There are two independent routes to a rate.

- **A cosine orbit.** `rate` and `rate_sweep` write the periodic orbit as a
  cosine series, take its fluctuation determinant in the same Fourier basis,
  and double both until `ln κ` settles. Each rate has an error bar. The
  matrices are dense, so this is for up to 64 coordinates.
- **A ring of beads.** `refine_index1` and `continue_beta` optimise a ring on
  its action, and `barrier_factor` or `rate_from_well` scores it with the
  determinant of the ring at the same number of beads. The ring is factored
  bead by bead, which reaches hundreds of coordinates. The error falls with
  the square of the number of beads; compare rings of different size to see
  it.

## Building

The crate needs a Rust toolchain (1.89 or newer) and network access on the
first build for two git-pinned dependencies. It needs no system LAPACK, no
C++ compiler and no other checkout: the Boltzmann constant it uses is
pinned in `src/rate.rs`.

```sh
cd crates/generic-pes-rate
cargo build --release
cargo test --release
```

Run the tests with `--release`. Two validation tests in `tests/validate.rs`
work on matrices of order 762 and take minutes even when optimised. That
file compares with LAPACK and links the system library.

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
`RigidFrame::Periodic` (translations only) for a periodic cell. The saddle
must be a stationary point of index one and every minimum one of index zero,
otherwise the call is refused.

It returns one `RatePoint` per temperature, from warm to cold: `log_kappa`,
its error bar `uncertainty`, the regime (`"above"` or `"below"` the
crossover), the number of cosines of the orbit and `certified`, which says
that the bar is at most `CERTIFIED_BAR = 1e-6`. A temperature that could not
be scored carries its error instead of a value. `rate_sweep` returns the same
rows with the frequencies of the saddle, the height of the barrier and the
crossover temperature.

`κ` is the factor over transition-state theory with quantum harmonic
vibrations. At `ħ = 1` the rate is

```
k = κ/(2πβ) · (Q‡/Q_r) · exp(−βV),    Q‡ = Π 1/(2 sinh(βω_i/2))
```

with the stable frequencies `ω_i` of the saddle, the partition function `Q_r`
of the reactant and the energy `V` of the saddle above the lowest minimum. A
rate in atomic units divided by `AU_TIME_S` is one in reciprocal seconds.

The bar is the numerical error of `ln κ` for this surface. Neither the error
of the semiclassical approximation nor that of the surface is in it.

## Limits of the cosine route

- The two formulas do not meet at the crossover temperature. Above it `κ` is
  the integral over the transmission of a parabolic barrier, below it the
  steepest-descent instanton. For the barrier `sech² q` they differ there by
  0.5 in `ln κ`, and next to the crossover neither is accurate.
- A barrier that is steeper than its parabola has periodic orbits also above
  the crossover temperature. They are not looked for.
- A free molecule is refused below the crossover, because the rotational
  factor of the orbit is missing. The `spectral-instanton` command has it.
- An orbit between two equal wells rests in both of them. Its negative
  eigenvalue falls like `exp(−βω/2)`, `ω` being the frequency of the wells,
  and the bar grows with its reciprocal. From about `βω = 55` on the
  temperature is refused.

## More

The lower-level pieces of the ring are public: `cosine_warm_start`,
`refine_index1` and `continue_beta` build and continue a stationary ring,
`barrier_factor` and `rate_from_well` score it, and the `logdet_*` and
`dense_logabs` functions evaluate the cyclic block determinants. `block_work`
counts the arithmetic that a ring costs. `API.md` describes the inputs,
outputs and refusals of both routes, and `THEORY.md` the formulas and the
checks.

Run `cargo doc --open` for the full API reference.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
