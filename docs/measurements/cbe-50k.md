# CBE 50 K determinant audit

> **The value on this page is not a rate.** At 50 K the straight orbit scored
> here has Morse index 3, not 1. On this surface, Corchado 2009 (CBE), it
> becomes unstable against a bend at 57.52 K. CCSD(T) energies keep the
> straight orbit stable at 55 K, so the instability belongs to the CBE surface
> and not to the reaction. The page checks the size of a determinant, `ln |...|`, and that check stands. The
> bend has to be integrated for a rate: the `rate` command gives `ln kappa =
> 88.755 ± 0.020` at 50 K, and the Gaussian value of one bent orbit of index 1
> is `93.290056`. See [the method page](../orgmode/method.org), section "A
> rate integrated over the bend".

Stack base: `f55bd738f88d101f1524486632fe8473d9397f98`
(tree `76889b8381db57f5f0fba69b05a4fcbf1975d288`). The fixed-grid
measurements were made on `c3c62cd608ab0026fd832172c5d216dcdabbd978`;
the intervening base commits do not change the rate solver.

These values use the pre-CODATA Boltzmann constant
`k_B = 3.1668152e-6`. They are not the pending CODATA rerun.

## Result

The certified pre-CODATA value of the straight orbit at 50 K, with the
absolute value of its determinant, is

```text
ln kappa = 91.1960117899 +/- 5.2e-8
```

The Euler-Maclaurin result supplies the narrowest derived bar. The production
chirped sector determinant, an independent sector run, and a dense Hill ratio
on the cold orbit all agree with it. The earlier seed-path Hill value is not a
finite-N error: its fixed-orbit Hill sequence is already converged at 2,048
nodes. Its bias comes from the seed orbit.

## Independent routes

| Route | ln kappa | Derived bar | Evidence |
|---|---:|---:|---|
| Chirped cold sector determinant | 91.196011790106 | 7.45e-8 | 192 cosines; stable through 768 cosines and an extra Newton step |
| Independent sector determinant | 91.19601178942 | 7.5e-8 | 192 cosines; six serial samples; 27,184 forces |
| Euler-Maclaurin-2 | 91.1960117899 | 5.2e-8 | Independent derived tail bar |
| Dense Hill ratio on the cold orbit | sector result + 1.6e-9 | -- | Same orbit, independent determinant representation |

The agreement of the dense Hill ratio and sector determinant on the same cold
orbit rules out a sector-determinant normalization bias.

## Seed-orbit Hill grid

The legacy seed orbit was solved once at 50 K. Its 256- and 512-cosine actions
agree by `7.11e-14`. The same stored orbit was then scored on each larger Hill
grid, serially on one core and one thread.

| N | ln kappa | Hill bar | Action | Hill modes |
|---:|---:|---:|---:|---:|
| 2,048 | 91.196014330558228 | 7.1132e-8 | -77.869367749326642 | 400 |
| 4,096 | 91.196014330558214 | 7.1132e-8 | -77.869367749326628 | 400 |
| 8,192 | 91.196014330561539 | 7.1132e-8 | -77.869367749326315 | 400 |
| 16,384 | 91.196014330558612 | 7.1132e-8 | -77.869367749326969 | 400 |

Least-squares fits in `x = N^-2`, with the input bars propagated through the
intercept weights, give:

| Tail model | N -> infinity intercept | Bar | Maximum fit residual |
|---|---:|---:|---:|
| `a + b N^-2` | 91.196014330559692 | 8.600e-8 | 1.95e-12 |
| `a + b N^-2 + c N^-4` | 91.196014330560118 | 1.012e-7 | 1.85e-12 |

A nested fourth-order Richardson intercept from 4,096, 8,192 and 16,384 nodes
is `91.196014330557318 +/- 1.344e-7`. Its bar is the absolute-weight
propagation of the three Hill bars plus the change between the two available
fourth-order extrapolants.

The quadratic intercept is `2.5405e-6` above the cold value. Increasing `N`
therefore does not move the seed result toward the cold result.

The seed and cold actions differ by only about `2e-13`, but this does not
certify their determinants. At a stationary orbit the action error is
second-order in the path error, whereas the fluctuation determinant changes at
first order. The 256-to-512 action check consequently accepted a seed orbit
whose Hill determinant is displaced by `2.54e-6`.

The repository's generic seven-mode stable-shooting route was also attempted
on the seed orbit. It stopped at 1,024 nodes with
`97.5749595768 +/- 8.54e-3`, far from both certified values and far outside
its own bar. It is not a usable third certificate for this molecular
zero-mode problem.

## Proton 50 K clean reproduction

The handoff-130 proton certificate reproduces from a fresh, detached clone of
`c3c62cd608ab0026fd832172c5d216dcdabbd978` with an empty `target/`.

Environment:

```text
CPU: Intel(R) Xeon(R) Processor, family 6, model 207, stepping 2
rustc: 1.88.0 (6b00bc388 2025-06-23), LLVM 20.1.5
target features: fxsr, sse, sse2
```

The CPU advertises FMA, but the Rust compilation target does not enable it.
The binary fixtures are reproducible repo-relative build outputs:

```text
mkdir -p build/measurements/proton-50k
python3 - <<'PY'
from pathlib import Path
from struct import pack

root = Path("build/measurements/proton-50k")
(root / "saddle.f64").write_bytes(pack("<dd", 0.0, 0.0))
(root / "minimum.f64").write_bytes(pack("<dd", 5.0, 5.0))
PY
```

The release build and each sample used:

```text
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 taskset -c 0 \
rustup run 1.88.0 cargo build --release \
  --manifest-path crates/spectral-instanton/Cargo.toml \
  --features gpridge --bin si-gpridge-cpmd

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 taskset -c 0 \
crates/spectral-instanton/target/release/si-gpridge-cpmd \
  --rate --surface proton --temperature 50 \
  --saddle build/measurements/proton-50k/saddle.f64 \
  --minima build/measurements/proton-50k/minimum.f64
```

All six samples were bitwise identical:

```text
ln kappa = 5274.948415518365
bar      = 6.886104540081747e-8
forces   = 5,660
HVPs     = 61,057
Richardson level = 9
```

No sample reached level 10 or failed convergence.

### Rust 1.83 check

An exact Rust 1.83.0 toolchain was installed:

```text
rustc 1.83.0 (90b35a623 2024-11-26), LLVM 19.1.1
```

A clean c3c62cd6 build cannot be made by that toolchain. Cargo 1.83 stops
before compilation because the pinned `eindir-core 0.6.0` manifest uses
edition 2024 and declares `rust-version = "1.88"`:

```text
feature `edition2024` is required
the package requires the Cargo feature called `edition2024`, but that feature
is not stabilized in this version of Cargo
```

| Toolchain | Clean build | Samples | ln kappa | Bar | Richardson level |
|---|---|---:|---:|---:|---:|
| Rust 1.88.0 | yes | 6 | 5274.948415518365 | 6.8861e-8 | 9 |
| Rust 1.83.0 | no: dependency MSRV 1.88 | 0 | -- | -- | -- |

The two claimed Rust 1.83 failures therefore cannot have come from a clean
build of unmodified c3c62cd6. Their level-10 message, `gap 3.801e-7 after
1.107e-7`, is consistent with running a stale pre-130 sector executable. The
clean reproduction excludes an uncommitted handoff state, different runtime
options, and FMA dependence on this host. No stopping tolerance or
Richardson rule was changed.

Raw rows and fits are in:

- `cold-hybrid-5-hill.csv`
- `cold-hybrid-5-fit.csv`
- `cold-hybrid-5-proton50.csv`
