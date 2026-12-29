# spectral-instanton

`spectral-instanton` computes instanton tunnelling factors for chemical
reaction rates. It represents the instanton orbit as a dealiased cosine
series in imaginary time, solves for it with Newton's method, and scores
the fluctuations around it with a Hill determinant. The result is `ln κ`,
the logarithm of the ratio of the instanton rate to quantum harmonic
transition-state theory. A separate numerical estimate describes convergence
of the orbit and fluctuation determinant.

The [reproducibility package](https://github.com/HaoZeke/spectral_instanton_repro)
maps the measured results to solver tags and contains the Python references,
the Snakemake workflow and the record checksums.

| Path | What it is |
|---|---|
| [`crates/spectral-instanton`](crates/spectral-instanton) | The library, the `spectral-instanton` command, and optional Python bindings |
| [`crates/generic-pes-rate`](crates/generic-pes-rate) | Rates on a potential of your own without LAPACK, as a library and as a command that asks any program for the surface: a cosine orbit with an error bar for up to 64 coordinates, and a ring of beads as an independent route |

## Prerequisites

A default build needs:

- Linux on x86-64. Other platforms are not tested.
- A Rust toolchain through [rustup](https://rustup.rs). The crate pins Rust
  1.89.0 in `rust-toolchain.toml`, and rustup installs it on first use.
- A system LAPACK and BLAS. On Debian or Ubuntu: `sudo apt-get install
  liblapack-dev libblas-dev` (or `libopenblas-dev`). On Fedora:
  `lapack-devel blas-devel`. On Arch: `lapack blas`.
- A C compiler and CMake, which two dependencies use in their build scripts.
- Network access on the first build, which fetches the dependencies from
  crates.io.

Nothing else is needed. In particular a default build does not need
gfortran, Python, or a C++ compiler. The H + CH4, malonaldehyde, gpridge
and CPMD examples each need more; the
[quickstart](crates/spectral-instanton/QUICKSTART.md) says exactly what.

## Install

```sh
git clone https://github.com/lode-org/spectral-instanton
cd spectral-instanton/crates/spectral-instanton
cargo build --release --bin spectral-instanton
```

The executable is `target/release/spectral-instanton` under that
directory. The first build compiles every dependency and takes a few
minutes.

## Quickstart

Run these from `crates/spectral-instanton`. Both examples use analytic
surfaces that are compiled into the program, so they need no input files
beyond the configuration.

### Symmetric Eckart barrier

```sh
cargo run --release --bin spectral-instanton -- rate examples/config/eckart.toml
```

The configuration asks for 150 K and 100 K on a barrier whose crossover
temperature is 300 K. Progress lines go to standard error; the report goes
to standard output as JSON. Its `results` array holds one row per
temperature. The fields to look at first, with the values this command
prints:

| `temperature_k` | `status` | `ln_kappa` | `stopping_bar.total` | `orbit.cosines` |
|---|---|---|---|---|
| 150.0 | `ok` | 8.16139185809867 | 9.89e-8 | 48 |
| 100.0 | `ok` | 17.958659304044595 | 9.31e-8 | 96 |

The last digits of `ln_kappa` can move with the BLAS library and the
processor; the change stays inside the stopping bar. The whole run takes
well under a second.

The same file drives the other two commands:

```sh
cargo run --release --bin spectral-instanton -- orbit examples/config/eckart.toml --format csv
cargo run --release --bin spectral-instanton -- scan examples/config/eckart.toml
```

### Proton transfer in a coupled double well

```sh
cargo run --release --bin spectral-instanton -- rate examples/config/proton.toml
```

This is a two-coordinate model at 150 K. Expected: one row with `status`
`ok`, `ln_kappa` 1114.3970945219687, `stopping_bar.total` 5.1e-8,
`orbit.cosines` 48 and `orbit.morse_index` 1.

### Reading the result

- `recommended` holds the rate to use, its estimated error and the reason.
  Near, at and above the crossover temperature it is the uniform rate.
  Far below it is `ln_kappa`, the plain rate of the single orbit.
- `status` is `ok`, `noise-limited`, `bend-unfinished`, `uncertain` or `refused`. A `noise-limited` row has
  a rate, but the forces are too noisy for the `certified` that was asked
  for, or products from their differences are not exact enough: it has the
  rate of `"production"`. A `bend-unfinished` row has a rate
  whose bar lacks what a soft bend does. An `uncertain` row has a rate whose
  error the run could not measure: its bar reaches to the rate without
  tunnelling. It has no bar where the potential has a second pass or a shoulder
  next to the saddle and the rate over both was not found. A refused row has no rate; its
  `refusal` field says why. The program does not print a partial rate as a
  success.
- The exit status is 0 when at least one temperature is `ok`, 3 when none
  is (the report is still written), and 2 when the configuration could not
  be read or run.
- `formula` says what `ln_kappa` is. On a `gaussian` row it equals
  `log_determinant + phase + rotation + stable_modes − action`, each listed
  under `components`. On a `bend-integrated` row it is the rate
  integrated over the soft bend, with the Gaussian value of one bent orbit
  beside it under `bend`. The Corchado 2009 (CBE) surface of H + CH4 gives
  such rows below 57.52 K. That is a property of the CBE surface and not of
  the reaction. The value jumps where the formula changes.
- `[internal_rotation]` in the configuration integrates the rate over a
  hindered rotation of one part of the molecule and prints it under
  `internal_rotation` beside the Gaussian rate. For OH + CH4 it lowers `κ`
  by a factor of 4.3 at 300 K and 3.4 at 60 K.

## Documentation

- [Quickstart](crates/spectral-instanton/QUICKSTART.md): all examples,
  including the optional ones and what each needs.
- [Documentation manual](docs/orgmode/index.org): installation, configuration
  and output reference, Python interface, the method on one page, Goswami
  factor, GPRidge curvature surrogate, limitations, and environment variables.
  Build it with `uv run --script docs/build.py --output target/site` from the
  repository root.
- [Changelog](CHANGELOG.md).
- [`crates/generic-pes-rate`](crates/generic-pes-rate/README.md): the
  companion crate for a potential of your own.
- [Reproduce the benchmark tables and figures](https://github.com/HaoZeke/spectral_instanton_repro).

## Tests

```sh
cd crates/spectral-instanton && cargo test
cd ../generic-pes-rate && cargo test --release
```

Run the `generic-pes-rate` tests with `--release`: two of its validation
tests work on matrices of order 762 and take tens of minutes even when
optimised.

Tests that need the H + CH4 surface are marked ignored unless the crate is
built with `--features cbe-surface`, which needs `python3` and `gfortran`.
One test (`tests/golden_rule.rs`) runs a reference script and needs
`python3` with `mpmath`, `numpy` and `scipy`. The tests of the
`generic-pes-rate` command run a small `python3` program. What the tests
assume about the BLAS and the C library is listed under
[limitations](docs/orgmode/limitations.org).

## Citing

Please cite the article named in [CITATION.cff](CITATION.cff).

## Licence

The software is licensed under either of the Apache License, Version 2.0
([LICENSE-APACHE](LICENSE-APACHE)) or the MIT licence
([LICENSE-MIT](LICENSE-MIT)), at your option. The vendored H + CH4
potential sources under `crates/spectral-instanton/cbe-surface/pot/` keep their upstream terms,
described in the README of that directory.
