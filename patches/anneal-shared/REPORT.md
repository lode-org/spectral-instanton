# anneal-shared

Base is the head of `origin/develop` for anneal 0.15.0, `bb8d08ba8706e7315edebf5dcfc9026078553d08`. Four commits, in `patches/anneal-shared/`. Library facts are from the published crate sources of the pinned releases. The documentation index used for library lookup had exhausted its quota, so it was not used.

## What changed

**Pins** (`Cargo.toml:115-154`, both `Cargo.lock` files, `tests/release_workflow_contract.rs`). Direct pins: `rgsafemath-core` 0.12, `rgmin` 2.2.1, `rgsaddle` 3.2.0, `rgdesc-core` 0.4.4, `linkcell` 0.8.9. `eindir-core` stays 0.6.0 because `rgmin` and `rgsaddle` pass its types (`Cargo.toml:116-118`). `gauss-jacobi-quad` 0.6.1 is in both locks through `rgmin` and is not a direct dependency: anneal does not call a Gauss-Jacobi rule. `cargo +stable tree -d --prefix none`, and the same with `--features rgsaddle,rgdesc`, does not list `rgsafemath-core` or `linkcell`. Each named crate appears at one version. Both locks name `linkcell` 0.8.9 only.

**Special functions.** `ln_gamma` is `ln_gamma_certified` (`src/movekernel.rs:127`). The Student t distribution is `student_t_cdf_certified` (`src/screen.rs:345`, `src/info_rl/voi_screen.rs:33`). The private continued fraction computed that probability, and after it was removed no anneal function returns an incomplete beta, so `beta_inc_certified` is not called. `normal_cdf_certified` is called directly at `src/funnel_bo.rs:617`, `:1080`, `:1090`, `src/methods/portfolio.rs:305`, `src/universal_coverage.rs:916`, `src/gpr.rs:693`, `src/soap_gp.rs:404`.

Closed forms, each on the caller: `ln Gamma(1/2) = ln(pi)/2` (`src/movekernel.rs:580`); Cauchy `F(1) = 3/4` and the `nu = 2` value `1/2 + 1/(2 sqrt(3))` (`src/screen.rs:359`, `src/info_rl/voi_screen.rs:364`); inverse Mills at 0 (`src/funnel_bo.rs:1185`); contraction probability one half at the prior mean (`src/methods/portfolio.rs:5813`); expected-improvement reflection (`src/universal_coverage.rs:940`). The existing libm table for `ln_gamma` remains at `src/movekernel.rs:590`.

**Cholesky.** Ten call sites now use `rgsafemath_core::SpdFactor` through `src/dense_factor.rs`: `src/descriptor_space/pullback.rs:351`, `src/dos.rs:727`, `src/funnel_bo.rs:1058` and `:1121`, `src/hmc/metric.rs:625`, `src/methods/amsa.rs:134`, `src/methods/bond_preconditioner.rs:86`, `src/residual_field.rs:191`, `src/soap.rs:3419`, `src/soap_gp.rs:424`. Log-determinants use `SpdFactor::log_det` (`src/dos.rs:519`, `src/funnel_bo.rs:1130`). A caller that jitters, refuses, or falls back to a diagonal keeps that rule. The funnel still stores a triangle because `extended_cholesky` (`src/funnel_bo.rs:433`) appends a row; `forward_substitute` stays at `src/funnel_bo.rs:1094`. The HMC velocity uses `SpdFactor::solve`; the hand-built diagonal that did not factor still uses the old substitution (`src/hmc/metric.rs:289`).

Five copies accepted a NaN pivot because `<= 0.0` is false for NaN. `cargo +stable test --lib -- a_matrix_with_one_nan_is_refused` on that code: 0 passed, 5 failed, 0 ignored, exit 101. After `SpdFactor`, the same command: 5 passed, 0 failed, 0 ignored, exit 0.

Sampling-loop callers were timed with `date +%s%N` around one run of the already built library-test binary and `--exact`. Elapsed nanoseconds, before then after, with the harness line in parentheses: HMC momentum draws 28949032 (0.02s) and 25323907 (0.02s); AMSA sphere 5068970 (0.00s) and 4300034 (0.00s); bond identity 4093200 (0.00s) and 3299102 (0.00s). Each later time is smaller, so all three callers stayed.

## Alike, and left in place

`rgmin::root::bisect` returns an exact zero or the adjacent-float endpoint with the smaller absolute value (`rgmin` 2.2.1 `src/root.rs`). These searches stop on a fixed budget or a gap and return a midpoint or an interior point: `src/free_energy.rs:101`, `src/info_rl/gibbs_kl.rs:127`, `src/known_basin.rs:2031`, `src/methods/dmc_population.rs:348`, `src/methods/population_annealing.rs:97`, `src/methods/cluster_hopping/config.rs:429`. `src/potentials/sutton_chen.rs:335` is a golden-section bracket.

`rgmin::small_eigen::jacobi_symmetric` stops on a relative coupling. `src/spectral.rs:45` stops on an absolute off-diagonal scale. The 3 by 3 rotations at `src/potentials/gmin_tip4p.rs:525`, `src/catalog/molecular.rs:1203`, `src/methods/floor_exit.rs:672` and `src/csm.rs:1075` keep their eigenvector order and sign.

`rgsaddle::solve_dense` is partial-pivoting LU. The Woodbury core stays at `src/hmc/metric.rs:554`. `rgsaddle::stats` is equilibration and autocorrelation. `src/screen.rs:285` is a plain Cholesky; `SpdFactor` uses a compensated product, so the triangle is not the same bits, and this copy was outside the ten sites. `src/tempering.rs:827` is Acklam's quantile; the certified normal quantile is a different approximation. `src/descriptor_space/universal.rs:924` evaluates associated Legendre values. `normal_pdf` stays the elementary formula (`src/funnel_bo.rs:1167`, `src/universal_coverage.rs:921`, `src/tail.rs:866`). The default SOAP path stays; agreement with `rgdesc-core` was not shown.

## Breaking changes

Programs that name `rgmin`, `rgsaddle` or `rgdesc-core` need 2.2.1, 3.2.0 and 0.4.4. `linkcell` is 0.8.9. `rgsafemath-core` 0.12 is a new direct dependency. A pivot that is not finite and positive, including a NaN, is refused. Compensated products can change the last bits of a factor and of a seed walk. No recorded walk was rewritten: the suites below passed, including the minimum, the energy and the ledger counts those tests already assert. No public signature was removed.

## Gates

`rustc +stable --version` is 1.101.0 (4fe83d837 2026-12-22). `rustc +1.89.0 --version` is 1.89.0 (29483883e 2025-08-04).

- `cargo +stable fmt --all -- --check` and `cargo +stable fmt -- --check`: exit 0. Stable rustfmt warns that `rustfmt.toml` asks for nightly options and ignores them.
- `cargo clippy --all-targets -- -D warnings`, and the same with `--features rgpot-ex` and `--features rgsaddle`, on 1.101.0 and on 1.89.0: exit 0.
- `cargo clippy --features ira,graphkey,featomic,rgdesc,conf,vesin-nl,bank-rpc,history-nng,capi,python,rgpot-ex,lammps --all-targets -- -D warnings` and `cargo clippy --all-targets --all-features -- -D warnings`: exit 0 on 1.89.0. On 1.101.0 the first run of each exited 101 in the C++ compiler check. After that driver could link the C++ standard library, the same two commands exited 0 (56.95s and 32.11s).
- `cargo +stable test --offline`: 199 harnesses, 2561 passed, 0 failed, 0 ignored, exit 0. Counts are the sum of the `test result` lines.
- `cargo +stable test --features ira,graphkey,featomic,rgdesc,conf,vesin-nl,bank-rpc,history-nng,capi,python,rgpot-ex,lammps --offline`: 201 harnesses, 2906 passed, 0 failed, 0 ignored, exit 0. An earlier invocation stopped in the linker (exit 101) before a test result; the disk was full of stale build trees and the linker reported signal 7. The command above is the run that executed the tests.
- `python -m maturin develop --features python,graphkey` with cargo 1.101.0: exit 0. `python -m pytest pytest/`: 2172 passed, 0 failed, 98 skipped, exit 0, 201.63s. The quickstart notebook executed with exit 0. ChemFit 3.1.1: 1009 passed, exit 0. ChemFit 4.0.0: 1005 passed, 4 skipped, exit 0. ChemFit `main`: 1005 passed, 4 skipped, exit 0.
- `pixi run -e docs docbld`: exit 0, and the log ends with `build succeeded.`
- `towncrier --version` is 26.9.0. `towncrier build --draft`: exit 0. The three fragments are included. `CHANGELOG.md` was not edited.
- `python -m maturin sdist`: exit 0. Installing that tarball and running `pytest pytest/test_cluster_search.py`: 35 passed, 0 failed, 0 skipped, exit 0, 3.90s.

## Not done

The workflow runs `cargo test` on the stable toolchain. The same rows were not repeated with 1.89.0. The macOS feature row, which omits `lammps`, was not run on this machine.
