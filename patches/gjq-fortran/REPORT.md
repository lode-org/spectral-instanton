# gjq-fortran

Base `28cbfbf` (v0.6.1, head of `develop`). Two commits. No public
interface of GaussJacobiQuad changed. The Rust crate was not edited.

## What changed

`subprojects/rgsafemath.wrap:3` checks out rgsafemath v0.12.0.
`meson.build:107-110` accepts an installed `rgsafemath` and
`rgsafemath_f90` only from 0.12.0 on, and otherwise uses the wrap.
`docker/caf/ci-entrypoint.sh:19` builds the Fortran module of that
release. `newsfragments/+rgsafemath-0.12.0.feature.md` records it.

Lines that name the current dependency now say v0.12.0:
`README.org:6` and `:97`, `python/README.md:16`, `docs/llms.txt:53`,
`docs/orgmode/explanation/benchmarks.org:37`,
`docs/orgmode/explanation/methods.org:98`, `docs/orgmode/index.org:50`,
`docs/orgmode/reference/c-api.org:149`, `docs/assets/og-card.svg:144`.

Lines that name the version a table was measured with stay at v0.6.0:
`README.org:22`, `docs/orgmode/explanation/benchmarks.org:93`,
`docs/orgmode/howto/accuracy.org:180`. `NEWS.md:100` is history.

## Calls

`git grep -n 'use rgsafemath' -- src interfaces test app` prints four
lines and exits 0: `src/gjp_sturm.f90:26` (`blue_norm2`),
`src/gjp_imtqlx_dc.f90:30` (`blue_norm2`, `dot2`, `safe_givens`),
`src/gjp_bogaert.f90:39` (`sincospi_certified_slice`),
`src/gjp_common.f90:24` (`sum2`).

Those five wrappers in `fortran/src/rgsafemath.f90` are the same text
at tags v0.6.0 and v0.12.0. The comparison printed `identical True`
and line counts 8, 8, 8, 8 and 9. No call was rewritten. The v0.12.0
changelog says every function of v0.11.0 returns the same bits, except
a NaN sign. The v0.11.0 changelog says most elementary and special
functions, including `sinpi` and `cospi`, return other bits, while the
reductions and the exact products keep theirs.

No kernel here is a private Cholesky, sinc or sum that v0.12.0 now
owns. `sincospi_certified_slice`, `sum2` and `dot2` are already the
shared calls. `gjp_log_gamma_jacobi_ratio` (`src/gjp_common.f90:161`)
is a ratio series; lines 195-199 add four `log_gamma` terms with
`sum2` only for small n, which is the path the series exists to avoid.
`ln_gamma_certified` and the Cholesky factor are C entry points in the
v0.12.0 header. A search of the Fortran module at that tag found
neither, and found no `two_sum`. The elemental `two_sum`,
`fast_two_sum` and `two_prod` (`src/gjp_dd.f90:139`, `:149`, `:161`)
stay, and so do the double-double Stirling tail and Jacobi moment
beside them.

## Breaking

Fortran, C and Python builds require rgsafemath >= 0.12.0. An older
pkg-config install is ignored. The Rust range is unchanged.

## Reference

Before the wrap change, a driver called `gauss_jacobi_rule` for auto,
gst, rec, rec_caf, gw, gw_caf, algo665, algo665_caf, algo665_dc,
algo665_dc_caf, sturm, sturm_caf, glr, glr_caf, bogaert and
bogaert_caf, for n = 2, 3, 5, 16, 64, 500 and (alpha, beta) = (0, 0),
(0.5, 0.5), (-0.5, 0.3), (2, -0.9), (10, 0). Each node was printed
with `ES24.16E3`, linked to the Meson library, then linked again after
the rebuild. `wc -l` printed 42528 for each capture.

ULP distance is the absolute difference of the ordered integers of the
little-endian binary64 bits, with the sign bit reflected. That check
printed `self_check 1 0 1`. The comparison printed `keys 42528 42528`,
`missing_after 0`, `missing_before 0`, `status_mismatches 0`.

Largest change, as node ULP, weight ULP, and rows that differ:

- algo665, algo665_caf, glr, glr_caf, gst, gw, gw_caf, rec, rec_caf,
  sturm, sturm_caf: 0, 0, 0
- algo665_dc and algo665_dc_caf: 0, 3, 3, at n=500, alpha=10, beta=0,
  index 497 (also 498 and 500)
- auto, bogaert, bogaert_caf: 1, 2, 28. The node of 1 ULP is n=500,
  alpha=beta=0, index 35. The weight of 2 ULP is index 86.

The 28 bogaert rows were polished with `jacobi_pair` from
`scripts/jacobi_analytic_dps30.py` at 80 decimal digits, two Newton
steps, and the weight of DLMF 18.9.17. The run printed
`weight_closer 8`, `weight_farther 4`, `weight_same_distance 16`.
The move farthest from the rounded weight is 1 ULP (n=64, index 21,
from 0 to 1). Index 86 goes from 2 ULP to 0. The node at index 35
goes from 1 ULP to 0.

For algo665_dc at n=500, alpha=10, beta=0, index 497, that check
printed a version weight ULP of 3, and a distance to the rounded
weight of 10426148940879294 before and 10426148940879291 after. gst,
rec and glr at that index are 0 ULP from the rounded weight in both
captures. gw is 11529496096393093 ULP from it and did not change.
The 3 ULP shift sits on a weight that was already far from the Jacobi
formula, so that kernel was left as it is.

## Gates

Commands are from the repository root unless noted. Counts are what
the command printed. A tool that prints no ignored count has none here.

- `python scripts/test_add_headers.py`: printed `ok`, exit 0.
- `meson test -C bbdir` with Meson 1.3.2, after
  `meson setup bbdir -Dfcoarray=single -Dwarning_level=1`: Ok 16,
  Fail 0, Skipped 0, Timeout 0 (Expected Fail 0, Unexpected Pass 0).
  Meson 1.13.1 could not read that build file and exited 1 before any
  test.
- `fpm test` with `-fcoarray=single`, the `rgsafemath.mod` include
  directory, and the Fortran and C library directories under
  `bbdir/subprojects/rgsafemath`: exit 0. `find build -type f -name
  'test_*' -executable` printed 15 names.
- `pytest pytests/` with `GJP_CINTERP` and `LD_LIBRARY_PATH` on the
  Meson C library and `PYTHONPATH=interfaces/PyInterface`: 106 passed,
  exit 0. An earlier run, before sympy, gmpy2 and scipy were
  installed, printed 6 failed, 70 passed, 14 skipped. Those 6 failures
  were `ModuleNotFoundError: No module named 'sympy'`.
- `python -m pip install --no-build-isolation .` with `PYTHONPATH`
  empty: exit 0. `pytest --import-mode=importlib python/tests`: 104
  passed, 1 skipped (`could not import 'torch'`), exit 0.
- In `crates/gauss-jacobi-quad`, every `cargo test --locked` line
  below printed 0 failed and 0 ignored. `--no-default-features
  --features spectral,dlpack`: 52 passed, rules 1, doc-tests 3.
  Default features: 9 passed, integration 5, rules 0, doc-tests 1.
  `--all-features`: 60 passed, integration 9, rules 1, doc-tests 3.
  All three used `--test-threads=1`. Before the gfortran library
  directory was on the link path, the default command exited 101
  with `unable to find library -lgfortran`.
- `black --check` on python, interfaces, pytests, scripts and app:
  39 files unchanged, exit 0. `isort --check-only --profile black` and
  `ruff` on the Python trees: exit 0. `fprettify -c .fprettify.rc -r
  -d src test app`: exit 0, and `wc -l` of the diff printed 0.
  `git diff --check` on the two commits was clean. No formatter
  rewrote a file, so there is no style commit.
- `nix` and `docker` are absent, so the OCI image was not built.
  `bash docker/caf/ci-entrypoint.sh` cloned rgsafemath v0.12.0 (the
  clone printed `fb2c8d5`) and compiled its Fortran module, then the
  link failed with `cannot find -lcaf_mpi`. With that library on the
  search path the link failed on `_gfortran_caf_*` because the linker
  dropped `-lcaf_mpi`. `GJP_CAF_LDFLAGS` set to
  `-Wl,--no-as-needed -lcaf_mpi -Wl,--as-needed` plus the MPI
  libraries made the entrypoint exit 0. It printed `CAF multi-image
  CI OK` and eight `OK mode=` lines, each with cafrun exit 0: single
  rec_caf nimg=2; sturm_caf, glr_caf, algo665_dc_caf, bogaert_caf
  nimg=3; batch gw and algo665 nimg=2; batch rec nimg=4.

## Not done

No test failed because of this dependency, so there is no failing
test followed by a repair. No assertion was weakened and no test was
deleted. The algo665_dc endpoint weights were not rewritten.
