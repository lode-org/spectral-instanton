# generic-pes-rate

Instanton rates on a potential of your own, from a command or from a library.
This is the small companion of [`spectral-instanton`](../spectral-instanton)
in the same repository: it needs no LAPACK and no C++ compiler, and a surface
is anything that returns energies, gradients and Hessians.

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

The crate needs a Rust toolchain (1.91.1 or newer) and network access on the
first build for the dependencies from crates.io. It needs no system LAPACK, no
C++ compiler and no other checkout: the Boltzmann constant it uses is
pinned in `src/rate.rs`.

```sh
cd crates/generic-pes-rate
cargo build --release
cargo test --release
```

Run the tests with `--release`. Two validation tests in `tests/validate.rs`
work on matrices of order 762 and take minutes even when optimised. That
file compares with LAPACK and links the system library. `tests/cli.rs` runs
the examples below and needs `python3`.

The command needs a few libraries for its files and its options. A crate that
calls only the library leaves them out with `default-features = false`.

## The command

`generic-pes-rate` reads one TOML file and reports a rate for each of its
temperatures. `examples/eckart.toml` describes a barrier that is built into
the program:

```toml
# A hydrogen atom and the barrier 0.0156 sech²(x/0.9) in hartree and bohr. The
# crossover temperature is 230 K.
schema_version = 1
temperatures = [300.0, 200.0, 100.0, 50.0]

[system]
name = "hydrogen atom at an Eckart barrier"
masses_amu = [1.00782503207]

[pes]
kind = "eckart"
barrier = 0.0156
width = 0.9
```

```sh
cargo run --release -- examples/eckart.toml
```

The report is JSON on standard output. Its `results` array holds one row per
temperature, from warm to cold. The fields to look at first, with the values
this command prints, rounded to their error bars:

| `temperature_k` | `regime` | `ln_kappa` | `uncertainty` | `cosines` |
|---|---|---|---|---|
| 300.0 | above | 1.2765115 | 7.0e-8 | |
| 200.0 | below | 3.14924311 | 7.2e-9 | 32 |
| 100.0 | below | 18.130995236 | 3.2e-10 | 128 |
| 50.0 | below | 62.39426240 | 1.9e-8 | 128 |

`--temperatures 250,150` takes the place of the temperatures in the file,
`--format csv` writes one line per temperature, and `--output rates.csv`
writes to a file. The exit status is 0 when at least one temperature gave a
rate, 3 when every temperature was refused (the report says why), and 2 when
there is no report.

### A surface of your own

With `kind = "command"` the surface is another program, in any language.
`examples/eckart_surface.py` computes the same barrier beside a harmonic
coordinate:

```python
"""0.0156 sech^2(x/0.9) + 0.02 y^2 in hartree and bohr for generic-pes-rate."""

import sys
from math import cosh, tanh

BARRIER, WIDTH, SPRING = 0.0156, 0.9, 0.04


def surface(x, y):
    """Energy, gradient and the rows of the Hessian."""
    t, s = tanh(x / WIDTH), cosh(x / WIDTH) ** -2
    return [
        BARRIER * s + 0.5 * SPRING * y**2,
        *(-2 * BARRIER / WIDTH * s * t, SPRING * y),
        *(2 * BARRIER / WIDTH**2 * s * (2 * t**2 - s), 0.0),
        *(0.0, SPRING),
    ]


for request in sys.stdin:
    geometries, coordinates = map(int, request.split())
    for _ in range(geometries):
        x, y = map(float, sys.stdin.readline().split())
        print(*surface(x, y))
    sys.stdout.flush()
```

The input file names the program, the saddle and the minimum of the reactant.
This is `examples/command.toml`:

```toml
# The same barrier beside a harmonic coordinate, computed by another program.
schema_version = 1
temperatures = [300.0, 200.0, 100.0, 50.0]

[system]
name = "Eckart barrier beside a harmonic coordinate"
masses_amu = [1.00782503207, 1.00782503207]

[pes]
kind = "command"
command = ["python3", "eckart_surface.py"]
saddle = [0.0, 0.0]
minima = [[-36.0, 0.0]]
```

```sh
cargo run --release -- examples/command.toml
```

The harmonic coordinate cancels against its partition function, and the rates
are those of the first example within the error bars.

The program is started once, in the directory of the input file. It reads
requests from standard input until that ends, and it answers on standard
output:

- A request is a line with the number of geometries and the number `d` of
  coordinates, and then one line of coordinates, in bohr, for each geometry.
- The answer is one line for each geometry: the energy, the `d` components of
  the gradient `dV/dx` and the `d²` elements of the Hessian, row by row, in
  hartree and bohr.

Flush the output after each answer, and write messages to standard error.
Print numbers with all their digits: the error bar does not contain the error
of the surface. A path has up to thousands of geometries, and a program that
computes them in parallel gains from it.

A program that writes no line for `timeout_s` seconds is given up, and the
message names the geometry that was due. The key belongs to `[pes]`. Its
default is one day, which leaves room for electronic structure that takes hours
a geometry. A program that writes all lines at the end of a request needs a
limit for the whole request.

A program that is given up has five seconds to end after its input closes and
five more after the signal `TERM`, then it is killed. Where `command` names a
program that starts the surface, that program has to pass the signal on, as
`uv run` does; a shell script starts the surface with `exec`.

## The library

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
`dense_logabs` functions evaluate the cyclic block determinants.
`ring_eliminations` counts the eliminations of a ring that a rate costs. `API.md` describes the inputs,
outputs and refusals of both routes, and `THEORY.md` the formulas and the
checks.

Run `cargo doc --open` for the full API reference.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
