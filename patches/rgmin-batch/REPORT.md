# Batch relaxation

Each candidate runs the `Solver` a run alone would use. The batch adds no step rule, line search, or stop test. The caller thread is the only one that calls the surface, so the objective need not be `Send`.

## Design

`Batch::run` (`src/batch.rs:424`) builds one `Solver` per candidate and drives it with `Solver::run` (`src/batch.rs:9`). Each candidate in flight runs on a scoped thread. That thread's objective posts the request and waits. The caller waits until every candidate in flight has asked or finished, then calls `BatchObjective::evaluate` once (`src/batch.rs:160`). `answers[i]` belongs to `requests[i]`. The requests of a round are in candidate order. The records come back in input order (`BatchReport`, `src/batch.rs:245`).

A shared condition wakes every worker that has already posted. Each worker waits on its own condition and wakes only the caller (`src/batch.rs:13`). The look is the spin count, then the yield count, then a park, at `src/batch.rs:583`. The park is the path used while the caller is inside the surface. The post is published under the scheduler lock so the wake cannot land before the caller parks.

`Method::Newton` and `Method::Dogleg` are refused by name before the first call (`src/batch.rs:529`, `BatchError::Hessian` at `src/batch.rs:324`). `Method::NewtonCg` and `Method::NewtonPcg` stay. Their products are finite differences of the fused value and gradient. No `Need` variant asks for a Hessian. `Need` is the value, the gradient, or both (`src/batch.rs:93`). A part of `Answer` that was not asked for stays empty (`src/batch.rs:123`).

`in_flight` of zero is `BatchError::InFlight` (`src/batch.rs:321`), including an empty list. A width above the list runs the list. An empty list returns no records and does not call the surface. A candidate that ends makes room for the next input on the next round. If at least one worker starts, a later spawn failure runs with fewer workers. If none start, the error is `BatchError::Thread`. `Control` limits, a frozen mask, objective bounds and a manifold apply per candidate. `with_max_rounds` stops the batch and sets `stopped_by_round_limit` on every candidate that had not finished. The evaluation count on that path is the number of answers already handed over.

A per-candidate answer error stops that candidate and the others continue. A non-finite value is handed to the session, which treats it as a run alone would. An error from the call is `BatchError::Surface` and keeps the finished records (`src/batch.rs:302`). A panic in the surface joins the workers and resumes the same payload. Those finished records are on the stack of `run` and drop with the unwind. The C entry catches that panic and returns `RGMIN_INTERNAL_ERROR` (`include/rgmin.h:2235`), and it writes every candidate that had already finished.

`rgmin_minimize_batch` is `include/rgmin.h:2241`. The interface minor is 80 (`include/rgmin.h:98`). `scripts/check_abi.py` printed "196 C functions match the baseline at ABI minor 80". The layout revision stays 7. Python `minimize_batch` is `python/rgmin/__init__.py:162`, bound at `python/src/ext.cpp:1023`. `in_flight` and `max_rounds` travel as keywords. An omitted keyword is the default, because this binding's object caster rejects `None`. Equal lengths in one round arrive as one row per request. Mixed lengths arrive as lists.

The primary source for candidates that join and leave during a batch is Cohen, Riebesell, Goodall, Kolluru, Falletta, Krause, Colindres, Ceder and Gangan, TorchSim, 2025, DOI 10.1088/3050-287X/ae1799, arXiv:2508.06628, cited at `src/batch.rs:26`. That engine shares one optimizer step across the systems. Here each candidate runs its own `Solver` and only the surface call is shared, so the record matches a run alone.

## Breaking changes

None. No existing public name, signature, field, or enum variant changes. The crate version stays 2.2.1. The C interface minor goes from 79 to 80 because the entry is new. Existing structs keep their layout.

`cargo semver-checks check-release --current-rustdoc <HEAD, default features plus capi> --baseline-rustdoc <2dd1794, the same features>`: 235 pass, 44 skip, exit 0, summary "no semver update required". The current JSON contains `BatchReport`. The baseline JSON does not. Both JSON files were produced by `RUSTC_BOOTSTRAP=1 cargo +stable rustdoc --locked --offline --lib --features capi -- -Z unstable-options --document-private-items --document-hidden-items --output-format=json --cap-lints=allow`. A `check-release --baseline-version 2.2.1` while the crate version is still 2.2.1 compared the tree to a copy of its own JSON, so that run is not the comparison above.

## Measurement

`nproc` printed 8.

`cargo +1.89.0 run --release --offline --example batch_cost`. The surface waits until the clock reaches 5 ms plus 0.05 ms times the number of requests. 64 clusters of 13 atoms, `maxiter` 3.

```
clusters 64 atoms 13
mode method in_flight calls evals seconds ns_per_eval
free-loop L-BFGS 1 320 320 0.000972 3038
free L-BFGS 1 320 320 0.004114 12856
free L-BFGS 64 5 320 0.006421 20064
free-loop FIRE 2 1 355 355 0.000668 1882
free FIRE 2 1 355 355 0.001920 5408
free FIRE 2 64 6 355 0.006225 17535
loop L-BFGS 1 320 320 1.638201 5119377
batch L-BFGS 1 320 320 1.648411 5151282
batch L-BFGS 8 41 320 0.228387 713708
batch L-BFGS 32 10 320 0.072592 226848
batch L-BFGS 64 5 320 0.048536 151674
loop FIRE 2 1 355 355 1.818636 5122919
batch FIRE 2 1 355 355 1.830447 5156188
batch FIRE 2 8 48 355 0.267297 752949
batch FIRE 2 32 12 355 0.085638 241233
batch FIRE 2 64 6 355 0.056714 159756
```

Free L-BFGS at 64 in flight is 20064 ns per evaluation, above 20 µs. Free FIRE 2 at 64 is 17535 ns per evaluation. The free loop of single L-BFGS runs is 3038 ns per evaluation. The gap is scheduling 64 threads on 8 cores. The same example with one shared condition printed 69092 ns per evaluation for free L-BFGS at 64. A long spin printed 396913. A longer look than the split at `src/batch.rs:583` printed 68166. The split in the tree is the one that was kept.

## Failing tests, then the repair

`cargo +1.89.0 test --offline --lib batch::tests -- --test-threads=8` while `run` returns before a worker starts: 2 passed, 12 failed, 0 ignored, 1070 filtered out.

`cargo +1.89.0 test --offline --test batch_surfaces -- --test-threads=1` on that tree: 0 passed, 1 failed, 0 ignored.

The same lib command after the coordinator is linked: 14 passed, 0 failed, 0 ignored, 1070 filtered out. The release surface suite below is that same test after the repair.

## Gates, result

Rust 1.89.0:

- `cargo +1.89.0 fmt --check --all`: exit 0
- `cargo +1.89.0 clippy --locked --all-targets --offline -- -D warnings`: exit 0
- the same clippy with `--features capi`, `--features highs`, `--features capi,highs`, and `--features capi,par,highs,slepc,primme,chase,libkrylov,descriptor`: exit 0
- `cargo +1.89.0 test --release --locked --offline --no-fail-fast --lib`: 1084 passed, 0 failed, 0 ignored, 0.51 s
- `cargo +1.89.0 test --release --locked --offline --no-fail-fast --test batch_surfaces -- --test-threads=1`: 1 passed, 0 failed, 0 ignored, 402.67 s
- `cargo +1.89.0 test --release --locked --offline --no-fail-fast --features capi --test c_headers --test cxx_headers`: `c_headers` 13 passed, 0 failed, 0 ignored, 0.22 s; `cxx_headers` 2 passed, 0 failed, 0 ignored, 1.40 s
- `RUSTDOCFLAGS="-D warnings" cargo +1.89.0 doc --locked --offline --no-deps --features capi,par,highs,readcon`: exit 0
- `cargo +1.89.0 build --release --locked --offline --lib`: exit 0, 57.01 s

Rust 1.100.1 and stable 1.101.0, the four clippy sets default, capi, highs, and capi,highs: exit 0. `cargo test --release --locked --offline --no-fail-fast --lib`: 1084 passed, 0 failed, 0 ignored (1.100.1 in 0.40 s, stable in 0.45 s).

Nightly 1.103.0: `RUSTFLAGS="-Zsanitizer=thread" cargo +nightly test -Zbuild-std --target x86_64-unknown-linux-gnu --lib batch::tests -- --test-threads=1`: 14 passed, 0 failed, 0 ignored, 1070 filtered out, 0.16 s. The log contains no ThreadSanitizer warning. This nightly rejects `-Zsanitizer` as a cargo flag, so the flag is the rustc one.

Python release extension, `CMAKE_BUILD_TYPE=Release`, `x86_64-linux-gnu-g++`, Rust 1.89.0, then `PYTHONPATH=python python3 -m pytest -q tests/python`: 322 passed, 21 skipped, 0 failed, 1.93 s. Of the skips, 19 are `No module named 'ase'`, one is an interpreter that holds the GIL, and one is a package that is not an installed distribution. `tests/python/test_hypothesis.py` is in the passed set. The crate has no property-test dependency, and none was added.

`python3 scripts/check_changelog.py`: 1 fragment, 0 lines under Unreleased. `python3 scripts/check_public_docs.py` and `python3 scripts/check_header_docs.py`: exit 0. `python3 -m towncrier build --draft --version 0.0.0`: exit 0. `emacs --batch -l export.el` from `docs/`: exit 0, and the worktree had no further diff. `abidiff` is not installed, so `check_abi.py` is the name check quoted above.

## Gates, base 2dd1794

`cargo +1.89.0 fmt --check --all`: exit 0. `cargo +1.89.0 test --release --locked --offline --no-fail-fast --lib`: 1070 passed, 0 failed, 0 ignored, 0.46 s. The result's lib suite is 1084. The 14 added tests are the batch module.

## Left out

`cargo test --release` for the feature sets other than the default, except the `capi` C and C++ consumers on 1.89.0. Each other set is another release build. The default lib suite, the surface suite, and the C consumers cover this change.

`readcon` and `periodic-product` release tests. `m4 --version` printed 1.4.19. GMP was not built. The real SLEPc, PRIMME, ChASE, and libkrylov libraries are absent. The all-features clippy row compiles the stubs, and that clippy passed. The LAMMPS job and the reusable Python workflows need the hosting service. Valgrind was not run on the C tests.

`rgmin_minimize` and Python `minimize` drive L-BFGS through a different loop from `Solver::run`. The C and Python tests compare batch widths with each other. The Rust tests compare `Solver::run`.
