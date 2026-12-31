# Quickstart

## Before you start

Prerequisites for the two analytic examples (Eckart and proton):

- Linux on x86-64, and a Rust toolchain through rustup. The crate pins Rust
  1.89.0 in `rust-toolchain.toml`; rustup installs it on first use.
- A system LAPACK and BLAS (`liblapack-dev libblas-dev` on Debian or
  Ubuntu), a C compiler, CMake, and `git`.
- Network access on the first build, for the dependencies from crates.io.

No cargo feature is needed for them, and no Fortran, Python or C++.

**Working directory.** Every command on this page runs from
`crates/spectral-instanton` in the repository. The example configurations
are named relative to it.

Build the executable once:

```sh
cd crates/spectral-instanton
cargo build --release --bin spectral-instanton
```

The `cargo run --release --bin spectral-instanton -- ...` lines below reuse
that build. They pass no `--features`; adding one rebuilds the crate.

## How a run is described

Every command reads one TOML file per system. Relative paths inside the
file are resolved from the file's own directory, not from the shell's
working directory. A numerical failure is reported as a typed `refused`
row; the program does not emit a partial rate as a success.

`strictness` defaults to `"production"`, matching `ColdOptions::default()`.
Set it to `"certified"` for the tighter orbit and determinant bars used by
the worked reference checks. `kb_convention` defaults to `"codata2018"`.
`"pre_codata"` selects the older Boltzmann constant used by the published
proton and H + CH4 reference values, and keeps the nominal temperature in
the output.

## Eckart barrier (no extra requirements)

```sh
cargo run --release --bin spectral-instanton -- \
  rate examples/config/eckart.toml
cargo run --release --bin spectral-instanton -- \
  orbit examples/config/eckart.toml --format csv
cargo run --release --bin spectral-instanton -- \
  scan examples/config/eckart.toml
```

`rate` and `scan` evaluate the configured temperature list. `orbit`
evaluates only its first temperature and returns the orbit diagnostics
with the same schema.

Progress lines such as `sector determinant level 5: 35 panels, ...` go to
standard error. The first command prints this report on standard output
(the `git_sha` value is the commit you built):

```json
{
  "charge": null,
  "command": "rate",
  "crossover": {
    "evaluations": {
      "forces": 0,
      "hessians": null,
      "hvps": 1
    },
    "failed_orbits": [],
    "orbits_at": [],
    "refusal": null,
    "temperature_k": 300.0,
    "wall_seconds": 0.099419895
  },
  "geometry": null,
  "kb_convention": "codata2018",
  "pes": "eckart",
  "provenance": {
    "blas": "OpenBLAS",
    "crate_version": "0.16.0",
    "git_sha": "<commit>",
    "thread_policy": "serial"
  },
  "results": [
    {
      "bend": null,
      "bend_estimate": null,
      "components": {
        "action": -5.999999999999997,
        "log_determinant": -1.731006449290362e-10,
        "phase": 2.1613918580986726,
        "rotation": null,
        "stable_modes": null
      },
      "evaluations": {
        "determinant_hvps": 748,
        "engine_calls": null,
        "exact_hvps": null,
        "forces": 1393,
        "gpridge": null,
        "hessians": null,
        "hvps": 3998,
        "orbit_hvps": 3249,
        "saddle_hvps": 1,
        "solver_force_requests": null
      },
      "formula": "gaussian",
      "internal_rotation": null,
      "ln_kappa": 8.16139185809867,
      "orbit": {
        "cosines": 48,
        "meeting": null,
        "morse_index": null,
        "newton_steps": 15,
        "rejected_steps": 0,
        "residual_norm": null,
        "rungs": 5,
        "turning_points": null
      },
      "plain_refusal": null,
      "recommended": {
        "bar": 0.41172118828671334,
        "formula": "plain",
        "ln_kappa": 8.16139185809867,
        "reason": "far below the crossover temperature the two are the same rate: they differ by 2.2e-3, less than a tenth of the bar"
      },
      "refusal": null,
      "status": "ok",
      "stopping_bar": {
        "above_target": null,
        "continuum_estimate": 4.88638613626806e-8,
        "determinant": 6.617444900424222e-24,
        "force_noise": null,
        "force_noise_allowed": null,
        "orbit": 5e-8,
        "products": 0.0,
        "roundoff": 6.268279838271311e-12,
        "symmetry": 0.0,
        "target_met": true,
        "total": 9.887012964251888e-8
      },
      "temperature_k": 150.0,
      "total_evaluations": {
        "forces": 2818,
        "gradient_equivalents": 18872,
        "hessians": null,
        "hvps": 8027
      },
      "uniform": {
        "bar": {
          "continuation": 0.0,
          "next_order": 0.40948638268222237,
          "numerical": 9.887012964251888e-8,
          "orbits": 0.0,
          "total": 0.409486481552352,
          "zero_point_push": 6.242497295688075e-22
        },
        "evaluations": {
          "forces": 1425,
          "hessians": null,
          "hvps": 4029
        },
        "ln_kappa": 8.159157151364308,
        "refusal": null,
        "temperature_ratio": 0.5,
        "zero_point_push": 0.0
      },
      "wall_seconds": 0.019914352,
      "warning": null
    },
    {
      "bend": null,
      "bend_estimate": null,
      "components": {
        "action": -16.000000000000004,
        "log_determinant": -0.34657359081362316,
        "phase": 2.3052328943245635,
        "rotation": null,
        "stable_modes": null
      },
      "evaluations": {
        "determinant_hvps": 1114,
        "engine_calls": null,
        "exact_hvps": null,
        "forces": 2431,
        "gpridge": null,
        "hessians": null,
        "hvps": 7910,
        "orbit_hvps": 6795,
        "saddle_hvps": 1,
        "solver_force_requests": null
      },
      "formula": "gaussian",
      "internal_rotation": null,
      "ln_kappa": 17.958659304044595,
      "orbit": {
        "cosines": 96,
        "meeting": null,
        "morse_index": null,
        "newton_steps": 19,
        "rejected_steps": 0,
        "residual_norm": null,
        "rungs": 5,
        "turning_points": null
      },
      "plain_refusal": null,
      "recommended": {
        "bar": 0.41509035003699,
        "formula": "plain",
        "ln_kappa": 17.958659304044595,
        "reason": "far below the crossover temperature the two are the same rate: they differ by 1.2e-5, less than a tenth of the bar"
      },
      "refusal": null,
      "status": "ok",
      "stopping_bar": {
        "above_target": null,
        "continuum_estimate": 4.3097936674755306e-8,
        "determinant": 6.617444900424222e-24,
        "force_noise": null,
        "force_noise_allowed": null,
        "orbit": 5e-8,
        "products": 0.0,
        "roundoff": 2.8553387210867613e-11,
        "symmetry": 0.0,
        "target_met": true,
        "total": 9.312649006196618e-8
      },
      "temperature_k": 100.0,
      "total_evaluations": {
        "forces": 4894,
        "gradient_equivalents": 36596,
        "hessians": null,
        "hvps": 15851
      },
      "uniform": {
        "bar": {
          "continuation": 0.0,
          "next_order": 0.41507812404087185,
          "numerical": 9.312649006196618e-8,
          "orbits": 0.0,
          "total": 0.41507821716736193,
          "zero_point_push": 1.4832388670386095e-21
        },
        "evaluations": {
          "forces": 2463,
          "hessians": null,
          "hvps": 7941
        },
        "ln_kappa": 17.958647171174967,
        "refusal": null,
        "temperature_ratio": 0.3333333333333333,
        "zero_point_push": 0.0
      },
      "wall_seconds": 0.081669826,
      "warning": null
    }
  ],
  "schema_version": 1,
  "strictness": "certified",
  "system": "symmetric Eckart toy",
  "target": 0.0001
}
```

This is the output of a release build on Linux x86-64 with OpenBLAS
0.3.26. The keys are printed in alphabetical order. `wall_seconds` differs
from run to run. The trailing digits of `ln_kappa` and of the bars can
differ with another BLAS library or processor; the difference stays inside
`stopping_bar.total`.

## Proton-transfer model (no extra requirements)

The coupled proton model exercises the generic `cold_ln_kappa_with_options`
route and its split force and Hessian-vector-product counters. Analytic
surfaces omit `system.geometry` and `system.masses_amu`; adding either is
rejected instead of being ignored.

```sh
cargo run --release --bin spectral-instanton -- \
  rate examples/config/proton.toml
```

Expected: one row at 150 K with `status` `ok`, `ln_kappa`
`1114.397094522047`, `stopping_bar.total` `8.540447553495715e-8`,
`orbit.cosines` 48 and `orbit.morse_index` 1.

## Exit status

| Status | Meaning |
|---|---|
| 0 | The report was written and at least one temperature has a rate. |
| 3 | The report was written and every temperature in it was refused. |
| 2 | The configuration could not be read, or the run could not start. |

## Optional: H + CH4 on the CBE surface

**Needs:** `python3` and `gfortran`, to build the potential library from
the Fortran sources under `cbe-surface/` of this crate. Build it
once, from the repository root:

```sh
(cd ../.. && python3 crates/spectral-instanton/cbe-surface/complex_step.py \
    crates/spectral-instanton/cbe-surface/pot build/cbe-complex build/libcbe.so)
```

The example configuration points at that file (`pes.library =
"../../../../build/libcbe.so"`, relative to the configuration). Then:

```sh
cargo run --release --bin spectral-instanton -- \
  rate examples/config/h-ch4-cbe.toml
```

The same reaction with its two reactants gives absolute rate constants in
cm³/s:

```sh
cargo run --release --bin spectral-instanton -- \
  rate examples/config/h-ch4-cbe-rate-constant.toml
```

```text
T (K)   ln kappa          numerical error             recommended k (cm³/s)               plain instanton k (cm³/s)           harmonic TST k (cm³/s)   formula
300     1.657801 ± 0.51   1.2e-2 (above the target)   9.9629e-20 (6.00e-20 to 1.65e-19)   1.8439e-19 (6.00e-20 to 5.66e-19)   1.8985e-20               uniform
250     2.736733 ± 0.37   5.8e-5                      3.4711e-21 (2.40e-21 to 5.02e-21)   4.2244e-21 (2.40e-21 to 7.44e-21)   2.2486e-22               uniform
200     5.221210 ± 0.36   5.8e-5                      5.5252e-23 (3.86e-23 to 7.91e-23)   5.6531e-23 (3.86e-23 to 8.28e-23)   2.9841e-25               uniform
300 K: the bar 1.2e-2 is above the target 1.0e-4: the target does not limit every part of it
```

At 300 K the rate is read from four orbits close to the crossover, which are
solved with few calls of the surface. That makes the numerical error large
there. With `orbit = "direct"` each of them is solved from the saddle, and
`ln κ` is 1.657801 with a numerical error of 6.0e-5.

Both rate constants come with the range that the estimated error of their
formula allows. The recommended one is the one to use. The plain instanton one
is the one to compare with published instanton rates. It breaks down towards
the crossover temperature, here 341 K.

The report also lists the barrier, the frequencies, the symmetry numbers and
degeneracies it used, and what the rate constants leave out. The table
`[rate_constant]` of the configuration names the atoms of each reactant.

`orbit` can also write the path of the atoms, with energies and forces,
to a file that chemparseplot and rgpycrumbs read:

```sh
cargo run --release --bin spectral-instanton -- \
  orbit examples/config/h-ch4-cbe.toml --orbit-file orbit.con
```

The research programs (`src/bin/si-*`), the examples and the tests find
the library at run time. They
look, in order, at the path in the `SPECTRAL_INSTANTON_CBE_LIB` environment
variable, at the library built by the `cbe-surface` cargo feature, at
`build/libcbe.so` under the working directory or any directory above it,
and beside the executable. To build the library as part of the crate and
run the tests that need it:

```sh
cargo test --features cbe-surface
```

## Optional: a surface of the potlibc catalogue

**Needs:** the [potlibc](https://github.com/OmniPotentRPC/potlibc) library with
its surfaces, built or installed separately. The installation page of the
documentation (`docs/orgmode/install.org` in the repository) says how it is
found.

```sh
cargo run --release --bin spectral-instanton -- \
  rate examples/config/h-ch4-potlibc.toml
```

`pes.surface` names the surface. This one, `ch52008`, is the surface of the
H + CH4 example above, and gives the same `ln κ`. For another surface change the
name, the geometry and the masses.

## Optional: malonaldehyde with an rgpot xtb engine

**Needs:** the generic xtb engine shared library from the
[rgpot](https://github.com/OmniPotentRPC/rgpot) project, built separately.
This repository does not build it. Set `pes.engine` in
`examples/config/malonaldehyde-xtb.toml` to the path of that library. The
text of the engine configuration (`testdata/malonaldehyde_xtb.capnp`) and
the saddle geometry (`testdata/malonaldehyde_saddle.con`) are in the
repository. The engine reads an encoded message and refuses the text.
`capnp` encodes it with the schema of the same rgpot:

```sh
mkdir -p ../../build
capnp encode /path/to/rgpot/CppCore/rgpot/rpc/Potentials.capnp BuiltinParams \
  < testdata/malonaldehyde_xtb.capnp > ../../build/malonaldehyde_xtb.bin
cargo run --release --bin spectral-instanton -- \
  scan examples/config/malonaldehyde-xtb.toml
```

`malonaldehyde_xtb.capnp` sets the SCF limit `accuracy = 0.0001`. The
products are differences of forces, so their error comes from this
limit. With libxtb 6.6.1 behind the interface of rgpot, 100 K then takes
about 44,000 force calls, and `ln κ` is 6.587957 with a numerical error
of `8.4e-5`. With `target = 1e-5` it takes 61,000 calls and the error
is `7.4e-6`.

This engine does not reach `strictness = "certified"`. A larger
`hvp_step_bohr` did not help. Asked for it, the program gives the rate
with the error that it reaches and says that the noise of the forces is
the reason.

Any rgpot engine that implements the registered generic engine ABI can
replace xtb by changing only `pes.engine` and `pes.config`.

## Optional: a rate from few forces and Hessians

**Needs:** the C library of [gpridge](https://github.com/TheochemUI/gpridge)
2.0.0 to 2.2.0, and the H + CH4 surface of the section above. Set
`surrogate.library` in the configuration to the path of the gpridge library.
It is loaded when the run starts, so the crate needs no feature.

```sh
cargo run --release --bin spectral-instanton -- \
  rate examples/config/h-ch4-cbe-surrogate.toml
```

The orbit and its determinant are solved on a Gaussian process that learns
forces and Hessians, for surfaces where each of them is expensive. This run
asks for 27 forces and 10 Hessians. `target` is the largest accepted error of
`ln κ`. The row is `uncertain` and the run ends with exit status 3, because the
error of the formula is not in it. The page `docs/orgmode/config.org` describes
both settings.

## Optional: gpridge curvature

**Needs:** the crate built with `--features gpridge`, and the gpridge C API
shared library (`libgpridge.so`) of version 1.0.0 to 2.2.0, which is a
separate project and is not built or fetched by this repository.

```sh
cargo build --release --bin spectral-instanton --features gpridge
```

`kind = "gpridge"` in `[pes]` adds `capi` (the path of that library),
`saddle_hessian`, and a nested `oracle` table whose kind is `rgpot` or
`cbe`. The Gaussian process supplies curvature while the oracle remains
the energy and force surface. Fit, observation, prediction, true-call and
Hessian statistics are emitted with each row. Without the feature, a
`gpridge` configuration is refused at run time.

The tests that call this library are ignored by default, and read its path
from the `GPR_CAPI` environment variable. `docs/orgmode/gpridge-abi.org` in the
repository has the commands. Read the limitations page of the documentation
(`docs/orgmode/limitations.org` in the repository) before using Gaussian process
curvature in a rate.

## Optional: CPMD

**Needs:** the crate built with `--features con,gpridge`, a CPMD engine
shared library and its parameter file, the gpridge C API library, and a
saddle geometry in `.con` format. None of these inputs is in the
repository. The entry point is the `si-gpridge-cpmd` program
(`cargo run --release --features con,gpridge --bin si-gpridge-cpmd -- ...`);
its module documentation (`src/bin/si_gpridge_cpmd.rs`) lists the flags. The ignored test `tests/cpmd_ladder.rs`
reads `CPMD_ENGINE`, `CPMD_PARAMS`, `CPMD_SADDLE`, `CPMD_HESSIAN`,
`CPMD_TEMPERATURES` and `GPR_CAPI` from the environment.

## Output

JSON keeps nested stopping-bar components, force and Hessian-vector-product
counts, rate terms, orbit diagnostics, refusals and provenance. CSV
flattens the same fields. Use `--format json|csv|text` and `--output FILE`
(`-` for standard output); command-line values override `[output]` in the
TOML file. Provenance includes the source commit and the BLAS
implementation found in the executable's dynamic links.

## Python

**Needs:** Python 3.9 or newer and [maturin](https://www.maturin.rs).
Build the same Rust execution layer as a Python extension, in a virtual
environment:

```sh
python -m pip install maturin
maturin develop --release
```

The project file enables the `pyo3` and `gpridge` features for this build;
the gpridge library is only loaded if a configuration asks for it.

```python
import spectral_instanton

payload = spectral_instanton.run(
    "examples/config/eckart.toml", command="rate", format="json"
)
```

The call returns exactly the serialized CLI payload as a string. It raises
`ValueError` for an unknown command or format and `RuntimeError` when the
configuration cannot be read or run. Per-temperature numerical failures
stay as `refused` rows in the payload; the call does not raise for them.
