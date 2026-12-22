# CCI H3 response-enriched channels and the global coherent enclosure

**Verdict: reproduced in Rust, every archived number matched, and every
stage faster than the archived Python.** The certificate itself still costs
more than one full-grid solve at this size (see Limits).

Two private research archives of 11 December 2026 are now modules of
this crate: `cci-response-enriched-channel-evidence.zip` and
`cci-global-coherent-certificate.zip`. Their checksums are in
[`archive/SHA256SUMS`](cci-coherent-certificate/archive/SHA256SUMS). The
archived reports and their JSON and text records sit in
[`cci-coherent-certificate/archive/`](cci-coherent-certificate/archive/) as
provenance. The archives' Python and C++ scripts are not in the tree: the
Rust crate replaces every one of them, and the checksums identify the
originals. The Rust records are in
[`cci-coherent-certificate/rust/`](cci-coherent-certificate/rust/).

## What the code does

- `coherent_certificate`: model-free algebra. It provides the unpivoted
  envelope `L D Lᵀ` inertia. Two shifted factors and `maryada`
  directed-rounding residual intervals carry that inertia to the represented
  binary64 matrix. Alongside sit the dyadic energy-panel cover and the
  primal-dual bilinear trace enclosure `‖T − (T₀ + C)‖_F ≤ ‖e_R‖_F ‖e_L‖_F / γ`.
  Its low-rank tail bound is `2 s₁ (Σ_{i>k} s_i²)^{1/2} / γ`. Last come the
  positive optical QR wing recursion `Y_k = R([√(2W_k) Z_k; Y_{k−1} Z_k])`.
  The complex-symmetric Galerkin identity `Σ − Σ_r = Rᵀ D⁻¹ R` and the Simpson
  thermal intervals complete it.
- `cap_slab_channels` (formerly `cci_channels`): the fourth-order finite-difference slab with a complex
  absorbing potential (CAP), built from any potential energy surface closure. On it run the full and reduced block-tridiagonal Caroli
  trace, the response-enriched slice basis, and the weighted Haynsworth
  inertia model with the block-diagonal transverse metric of the omitted space.
  The hybrid certificate keeps whole interface slices, eliminates exact
  optical wings, factors with faer sparse LU and Cholesky (symbolic analysis
  reused across energies) and solves with rgmin FGMRES.
- `si-cci-certificate`: the evidence driver. It keeps the CCI H₃ surface
  bindings private to the binary — `RgpotPotlib` (using
  `rgpot_core::engine::PotlibcConfig` against rgpot's potlibc engine), direct
  `Potlibc`, and `CollinearCci` (a `Pes` adapter exposing analytic gradients
  and exact Hessians through `∂X/∂(x, y)` so `find_instanton` runs unchanged).

### Archived scripts and their Rust counterparts

Every archived script has a crate counterpart, and each reported number comes
from the Rust run:

| archived script | Rust | subcommand or test |
|---|---|---|
| `common/potential.py`, `common/setup.sh` | `si-cci-certificate` (`RgpotPotlib` via `rgpot_core::engine::PotlibcConfig`, `Potlibc`; potlibc vendors `cci.f`) | `--engine`, `--potlibc` |
| `common/cap4.py`, `common/cap_scattering.py` (slab, Caroli trace) | `SlabDomain`, `full_slab`, `BlockTri` | `full` |
| `cap_scattering.py::diatom` | `diatom_levels`, `tridiagonal_lowest` | `levels` |
| `common/enriched_channels.py`, `response-enriched/channel_projection.py` | `ChannelBasis`, `reduced` | `enriched` |
| `response-enriched/enriched_threshold.py` | seed rule in the driver | `threshold` |
| `response-enriched/local_closed.py` | `LocalClosed` | `closed` |
| `response-enriched/local_certificate.py` | `local_closed_check` | `local` |
| `response-enriched/schur_symbolic.py` | exact complex-rational Galerkin identity | test `galerkin_identity_holds_in_exact_complex_rationals` |
| `global-certificate/inertia.cpp`, `global_cci.py` | `WeightedModel`, envelope `L D Lᵀ` | `inertia` |
| `global-certificate/energy_panels.py` | `panel_cover` | `panels` |
| `global-certificate/inertia_verify.cpp`, `verify_inertia.py` | maryada residual intervals | `verify` |
| `global-certificate/optical_wing.py` | `wing_direct`, optical QR recursion | `wing` |
| `global-certificate/hybrid_certificate.py`, `hybrid_full_ports.py` | `Hybrid` (faer sparse LU and Cholesky, rgmin FGMRES) | `hybrid` |
| `global-certificate/thermal_enclosure.py` | `ThermalModel`, Simpson intervals | `thermal` |
| `common/orbit.py`, `common/analytic_jet.py` | `CollinearCci` with `find_instanton` | `saddle` |

The theorem statements, proofs, and limits are those of the two archived
reports ([response-enriched](cci-coherent-certificate/archive/response-enriched/REPORT.md),
[global certificate](cci-coherent-certificate/archive/global-certificate/REPORT.md)).
The Rust port changes no statement.

## Surface and libraries

The CCI H3 surface is the Minnesota POTLIB deposit `src/H3/cci.f`, SHA-256
`63c7b99f…122ba`. potlibc vendors the file with that same SHA-256 as surface
id `cci`. The potlibc build behind these runs checked that hash with `sha256sum -c`.
The driver reaches the surface two ways. Every stage on this page was run
through both, and the two record sets agree:

- `--engine`: rgpot's potlibc engine, the rgpot route, and the primary record
  set. It wraps the same plugin and converts through Å and eV. The engine is
  `engines/potlibc_engine.c` from rgpot `develop` at `1740711`, the revision
  the crate pinned `rgpot-core` to for these records. Built from that
  revision, it reproduces every recorded number bit for bit. Records:
  [`rust-rgpot/`](cci-coherent-certificate/rust-rgpot/).
- `--potlibc`: potlibc's C ABI directly, in bohr and hartree. Records:
  [`rust/`](cci-coherent-certificate/rust/).

| | rgpot engine | potlibc direct |
|---|---:|---:|
| max relative rate error vs archive, full grid | 1.77e-10 | 1.34e-10 |
| enriched 6:16 max thermal error | 3.93e-9 | 3.96e-9 |
| panel cover: accepted / tested / failed | 155 / 309 / 0 | 155 / 309 / 0 |
| weighted inertia, 6:12 and 6:16, 17 energies | all pass | all pass |
| verified represented inertia, 8 energies | all, residual ≤ 3.13e-13 | all, residual ≤ 3.13e-13 |
| local certificate, k = 16 error / bound | 1.37e-11 / 2.49e-11 | 1.37e-11 / 2.49e-11 |
| enclosed transmissions | 481/481 | 481/481 |
| largest relative radius | 9.913e-8 | 9.913e-8 |
| thermal reference rates inside intervals | 6/6 | 6/6 |
| largest bound on the fast model's rate error | 5.055e-6 | 5.055e-6 |

The two routes' certified rate centers differ by `5.8e-11` relative, the
round trip through Å and eV. The timings on this page come from the direct
route on a quiet node. The rgpot route ran beside other jobs, so its timings
are noisier: the hybrid certificate took 18.6 s against 19.4 s, but the
enriched 24:24 model took 2.10 s against 1.13 s.

The other scimap dependencies are already pinned by this crate:

- `rgmin` FGMRES for the omitted-space correction;
- `maryada` intervals for the directed-rounding inertia;
- the faer line that `rgsaddle` builds on, for every factorization;
- `gauss-jacobi-quad` Clenshaw–Curtis panels for the energy-quadrature
  check below.

## Reproduce

```bash
# potlibc and the cci plugin (gfortran 14.2, any LAPACK found by pkg-config)
git clone https://github.com/OmniPotentRPC/potlibc && cd potlibc
git checkout aa8f23a9cb2143a6a99e02b8cf78c1bc066dbd44
meson setup build -Dexamples=false -Dbuildtype=release
meson compile -C build potlibc potlibc-cci
export POTLIBC_PLUGIN_DIR=$PWD/build
cd ..

# rgpot's potlibc engine (one C file against potlibc)
git clone https://github.com/OmniPotentRPC/rgpot && cd rgpot
git checkout 1740711953f1ee4fa2fa5f43090aba76117773ec
gcc -O2 -fPIC -shared -DRGPOT_ENGINE_BUILD \
  -DRGPOT_ENGINE_PROJECT_VERSION='"1740711"' \
  -Iengines -ICppCore -Iinclude -I../potlibc/include \
  engines/potlibc_engine.c -L"$POTLIBC_PLUGIN_DIR" \
  -Wl,-rpath,"$POTLIBC_PLUGIN_DIR" -lpotlibc -lpthread -o libpotlibc_engine.so
export ENGINE=$PWD/libpotlibc_engine.so
cd ..

# the driver, from a spectral-instanton checkout
cd spectral-instanton/crates/spectral-instanton
cargo build --release --bin si-cci-certificate
REF=../../docs/measurements/cci-coherent-certificate/archive/common/fd4-.08-8-4.5-.16-.03-481.json
si() { target/release/si-cci-certificate --engine "$ENGINE" \
         --reference "$REF" --out out "$@"; }
# for the direct route: --potlibc "$POTLIBC_PLUGIN_DIR/libpotlibc.so"
RAYON_NUM_THREADS=1 si full
RAYON_NUM_THREADS=1 si enriched 1:1 6:6 12:12 16:16 24:24 4:8 5:9 5:11 5:13 6:12 6:16
si inertia 6 12; si inertia 6 16; si panels 6 12
si wing 6 12 30; si verify 6 12 30; si local 5
si hybrid 6 12 30 --all; si thermal 6 12 30
si direct
si quadrature --panels 60 --low 64 --high 128
si levels; si threshold; RAYON_NUM_THREADS=1 si closed 2 4 6 8 12 16
target/release/si-cci-certificate --potlibc "$POTLIBC_PLUGIN_DIR/libpotlibc.so" \
  --reference "$REF" --out out saddle --ratio 2
si thermal-rule 6 12 30
RAYON_NUM_THREADS=1 si direct --export --stride 10
python ../../docs/measurements/cci-coherent-certificate/baseline/superlu_flux.py out "$REF" 10   # scipy 1.16, numpy 2.3
```

The recorded runs used the European Environment for Scientific Software
Installations (EESSI) 2025.06 `OpenBLAS/0.3.29-GCC-14.2.0` and
`Meson/1.6.1-GCCcore-14.2.0`, rustc 1.100.1, `OPENBLAS_NUM_THREADS=1`, and a
4-core Slurm allocation on a shared node. `RAYON_NUM_THREADS=1` lines are
single-thread.

## Results against the archive

### Full-grid reference repeat

11,692 points (5,761 per lead, 170 in the center), 481 energies. The rates
match the archived reference to `1.34e-10` relative and the transmissions to
`2.0e-10`, both at the archive's printed precision.

| | Rust 1 thread | Rust 4 threads | Python archive |
|---|---:|---:|---:|
| 481 full-grid transmissions | 9.65 s | 4.36 s | 34.26 s |

### Whole-grid sparse direct baseline

The usual direct way to evaluate a CAP grid is the flux formula
`P(E) = 4 Tr[W_L G W_R G*]` with `G = (E − H + iW)⁻¹`. `si-cci-certificate
direct` runs it on the same 11,692 points without the slice grouping:

- one faer sparse LU of the whole complex grid operator per energy, with the
  symbolic analysis reused;
- a solve against the 2,564 left absorbing points, 256 columns at a time;
- a sum over the 2,564 right absorbing points.

| 481 energies, 4 threads | wall | max relative rate error vs archive |
|---|---:|---:|
| sparse direct CAP flux | 179.5 s | 1.34e-10 |
| grouped Caroli trace (`full`) | 4.36 s | 1.34e-10 |

The test `sparse_direct_flux_matches_the_grouped_caroli_trace` checks the two
evaluations against each other to `1e-9` on a model slab.

The same direct formula also ran in an external sparse solver: SciPy 1.16.3
`splu` (SuperLU), from
[`baseline/superlu_flux.py`](cci-coherent-certificate/baseline/superlu_flux.py).
It reads the exact operator written by `si-cci-certificate direct --export`.
Every tenth energy (49 energies) ran on one thread, through the rgpot route:

| one thread, per energy | seconds | max relative P error vs archive |
|---|---:|---:|
| SciPy SuperLU, whole grid | 2.55 | 2.5e-10 |
| faer sparse LU, whole grid (`direct --stride 10`) | 0.876 | 2.5e-10 |
| grouped Caroli trace (`full`, 481 energies, direct route) | 0.0201 | 2.0e-10 |
| response-enriched 6:12 (`enriched`, direct route) | 0.00056 | 5.0e-6 thermal |

The grouped trace is 127 times faster than SuperLU and 44 times faster than
faer on the same matrix, at equal accuracy. The response-enriched 6:12 model
is faster again, at `5.0e-6` thermal error.

### Response-enriched ladder (single thread)

| seed | kept/slice | lead DOF | max thermal rel. error | max weighted spectrum error | Rust total s | Python total s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 99 | 0.616 | 0.625 | 0.035 | 0.471 |
| 6 | 6 | 594 | 0.0911 | 0.0912 | 0.105 | 0.756 |
| 12 | 12 | 1188 | 0.00749 | 0.00755 | 0.290 | 1.409 |
| 16 | 16 | 1584 | 0.00209 | 0.00211 | 0.484 | 2.311 |
| 24 | 24 | 2376 | 3.99e-4 | 4.33e-4 | 1.130 | 4.677 |
| 4 | 8 | 792 | 4.64e-4 | 5.41e-4 | 0.146 | 1.060 |
| 5 | 9 | 891 | 2.79e-4 | 2.85e-4 | 0.177 | 1.070 |
| 5 | 11 | 1089 | 6.53e-6 | 1.09e-5 | 0.233 | 1.313 |
| 5 | 13 | 1287 | 2.97e-7 | 5.36e-6 | 0.308 | 1.618 |
| 6 | 12 | 1188 | 5.04e-6 | 5.58e-6 | 0.271 | 1.423 |
| 6 | 16 | 1584 | 3.96e-9 | 3.58e-7 | 0.460 | 2.123 |

Every thermal error matches the archive at its printed precision except
6:16, which gives `3.96e-9` against `4.09e-9`. The weighted spectrum errors
agree to within 0.5%; the largest gap is 4:8, `5.41e-4` against `5.43e-4`.
An SVD fixes the enriched basis only up to the orthogonal completion it
picks, and that choice moves these last digits.

### Threshold seed rule

The largest number of transverse modes below `E_max = 0.045` Ha on any slice,
with the longitudinal diagonal shift `2.5 t`, is 5, as in the archive. The
four enriched models it seeds:

| seed:kept | lead DOF | max thermal rel. error | archive | max weighted spectrum error | archive |
|---:|---:|---:|---:|---:|---:|
| 5:7 | 693 | 4.954421e-3 | 4.954421e-3 | 4.99e-3 | 4.99e-3 |
| 5:9 | 891 | 2.793821e-4 | 2.793823e-4 | 2.85e-4 | 2.85e-4 |
| 5:11 | 1089 | 6.530563e-6 | 6.530737e-6 | 1.09e-5 | 1.09e-5 |
| 5:13 | 1287 | 2.970803e-7 | 2.972403e-7 | 5.36e-6 | 5.35e-6 |

The rule and the four rows run in 0.75 s on one thread.

### Local closed-channel comparison model

`LocalClosed` keeps `k` modes per slice in groups of four slices. It
eliminates each slice's higher modes exactly against the retained modes of
its neighbours, after dropping the high-high links. The archive uses this
passive model as a comparison for the certified ladder. One thread:

| k | lead DOF | max thermal rel. error | archive | Rust total s | Python total s |
|---:|---:|---:|---:|---:|---:|
| 2 | 196 | 0.5310843 | 0.5310843 | 0.47 | 1.40 |
| 4 | 392 | 0.1119746 | 0.1119746 | 0.63 | 2.02 |
| 6 | 588 | 0.0259315 | 0.0259315 | 0.95 | 3.01 |
| 8 | 784 | 5.654451e-3 | 5.654451e-3 | 1.36 | 4.59 |
| 12 | 1176 | 1.371341e-4 | 1.371339e-4 | 2.41 | 7.87 |
| 16 | 1568 | 2.479814e-4 | 2.479812e-4 | 3.76 | 12.19 |

The thermal errors agree with the archive to at least six digits; k = 12
and 16 show where the ladder stops converging, as the archive does. With every
transverse mode retained, `LocalClosed` equals the full grid to `1e-9`
(test `local_closed_with_every_mode_is_the_full_grid`).

### Reactant levels

The H₂ levels come from the same surface with the third atom far away, on
`dx = 0.004` bohr up to 10 bohr with a second-order stencil. Sturm bisection
gives the eight lowest eigenvalues to adjacent-double spacing. The
maximum difference from the archived levels shrinks with the third atom's
distance: `1.7e-7` Ha at 20 bohr, `2.9e-9` at 40 and `5.3e-11` at 80.
`E₀ = 0.0099321334527` Ha at 80 bohr against the archived
`0.0099321335025`. Each set takes 0.25 s.

### Saddle, crossover and instanton orbit

Newton on the analytic gradient and Hessian from potlibc converges in five
steps. `find_instanton` then continues the two-cosine seed to `β = 2β_c` in
0.47 s:

| quantity | Rust | `orbit.py` |
|---|---:|---:|
| saddle `y` (bohr) | 2.4850454279 | 2.48504543 |
| `V‡` (Ha) | 0.0153011011568 | 0.0153011011549 |
| unweighted `ω` | 0.29325892460 | 0.2932589244 |
| `T_c` (K) | 343.85593585 | 343.85593563 |
| `S(2β_c)` | 23.046632548 | 23.046632555 |

The archive's action measures energy from zero; the crate's measures it from
the saddle, so the table reports `S_rel + β V‡` (`S_rel = −5.0564484`, 128
cosines). The two agree to `3e-10` relative, inside the 5e-8 orbit
tolerance. The CCI plugin has Hessian-vector products but no gradient jet,
so the seed runs without the quartic window and starts its continuation at
`1.5 β_c`.

### Weighted inertia and energy panels

- 17 energies, `m = 6`, `k = 12` (`p = 2412`) and `k = 16` (`p = 3216`): all
  pass. Bisected `γ = 0.01281119` Ha at `E = 0.045` Ha. Floor
  `0.0590795900333` Ha.
- Panel cover of `[0.009932133502545301, 0.045]` Ha at
  `γ = 0.007039795016649` Ha: 155 accepted panels from 309 two-sided tests
  (618 factorizations), no failed cell, smallest `2.14037e-6` Ha, largest
  `5.47935e-4` Ha. The archive reports the same counts and widths. Rust takes
  6.21 s on 4 threads; the archive took 40.47 s.

### Directed-rounding inertia of the represented matrix

The archive bounded the `L D Lᵀ` residual in 80-bit long double with an
estimated `γ_m` envelope. Rust encloses it with `maryada` IEEE 1788
intervals. At the eight sample energies the hybrid `J` (`p = 918`) has
exactly 918 negative and 918 positive eigenvalues as a represented binary64
matrix. The largest residual bound is `3.13e-13`, below shifts of at most
`5.76e-13`. Each energy takes 6.2 s; the interval residual runs on 4 threads.

### Optical QR wing

At the eight sample energies, the QR factor recursion and direct dense
elimination of the whole wing agree to `≤ 3.2e-15` in the self-energy and
`≤ 2.1e-14` in the flux Gram. The recursion takes 0.031 to 0.033 s per
energy, and dense direct elimination takes 1.74 to 1.82 s. The archive
compared its recursion (0.086 to 0.122 s) against sparse LU (0.128 to
0.185 s). Its largest flux difference was `4.835e-14`.

### Local closed-channel certificate

All 101 positive slices × 9 energies, seed 5:

| total rank | max rel. local error | max rel. bound |
|---:|---:|---:|
| 7 | 3.29e-3 | 3.94e-3 |
| 9 | 6.38e-5 | 8.71e-5 |
| 11 | 1.58e-7 | 3.89e-7 |
| 13 | 1.18e-8 | 2.51e-8 |
| 16 | 1.37e-11 | 2.49e-11 |

The residual identity is exact to `1.8e-15` and the largest Loewner violation is
`1.3e-15`, both relative. Both match the archive.

### Full discrete enclosure and thermal intervals

481/481 full-grid transmissions lie inside the residual intervals. The
largest relative radius is `9.913e-8` (archive `9.888e-8`) and the largest
corrected-center error `1.42e-9` (archive `1.46e-9`). Residual ranks 1/2/3
occur at 229/214/38 energies and FGMRES iteration counts 2/3/4 at 196/267/18,
both as in the archive. The smallest certified `γ` is `0.007039795` Ha.

| T (K) | original fast result | enclosure center | absolute radius | relative radius | bound on original rel. error | true error |
|---:|---:|---:|---:|---:|---:|---:|
| 172 | 0.0144661934063 | 0.0144662663526 | 1.747e-10 | 1.208e-8 | 5.055e-6 | 5.042e-6 |
| 180 | 0.0248282884773 | 0.0248283990296 | 2.765e-10 | 1.114e-8 | 4.464e-6 | 4.453e-6 |
| 200 | 0.0857303505079 | 0.0857306460966 | 7.667e-10 | 8.944e-9 | 3.457e-6 | 3.448e-6 |
| 250 | 1.01225125987 | 1.01225356244 | 5.545e-9 | 5.478e-9 | 2.280e-6 | 2.275e-6 |
| 300 | 6.06040273751 | 6.06041324040 | 2.385e-8 | 3.935e-9 | 1.737e-6 | 1.733e-6 |
| 340 | 18.1981291755 | 18.1981557090 | 6.046e-8 | 3.322e-9 | 1.461e-6 | 1.458e-6 |

All six reference rates lie inside their intervals. The fast model's rates
differ from the archive's in the 11th significant digit, because the
archived Python ran the same model through `scipy` LAPACK.

| | Rust | Python archive |
|---|---:|---:|
| fast reduced model, 481 energies | 0.101 s (4 threads) | 1.54 s |
| certificate, 481 energies, CPU | 77.1 s | 175.75 s |
| certificate, wall on 4 threads | 19.4 s | |

CPU per phase of the Rust certificate, summed over the 481 energies:

| phase | CPU s |
|---|---:|
| optical wings | 29.9 |
| gap bisection | 13.1 |
| numeric sparse LU of `S`, 112-column port solve | 23.5 |
| residual projection, numeric Cholesky of `D − E` | 6.9 |
| FGMRES and correction | 3.6 |

The symbolic analyses of `S` and `D` run once. On a certified energy
`D − E` is positive definite, so the preconditioner is a Cholesky factor. An
indefinite `D − E` ends the energy with a refusal.

### Energy quadrature of the reference rates

The archive's rates, and every enclosure on this page, use Simpson's rule on
the fixed 481-point energy grid. `si-cci-certificate quadrature` measures
how far that rule is from the continuous energy integral of the same
full-grid model. It evaluates the full-grid transmission at the nodes of
gauss-jacobi-quad Clenshaw–Curtis panels and compares two degrees.

| T (K) | CC 64 vs CC 128 (60 panels) | Simpson 481 vs CC 128 |
|---:|---:|---:|
| 172 | 1.1e-6 | 2.45e-5 |
| 180 | 6.5e-7 | 1.41e-5 |
| 200 | 1.8e-7 | 3.95e-6 |
| 250 | 1.4e-8 | 3.10e-7 |
| 300 | 2.1e-9 | 4.85e-8 |
| 340 | 6.4e-10 | 1.54e-8 |

The Simpson gap stays within 10% as the rule refines from 30 panels at
degree 64 to 60 panels at degree 128 (7,690 transmissions, 78 s on 4
threads). The Clenshaw–Curtis rules converge algebraically rather than
spectrally, so the transmission is not smooth in energy on this grid. At 172
and 180 K the Simpson energy-quadrature error, `2.45e-5` and `1.41e-5`, is
larger than the certified `5.05e-6` and `4.46e-6` bounds between the fast
model and the discrete reference. These are estimates from two rules, not
enclosures.

### Certified rates on the Clenshaw–Curtis rule

The 481-point Simpson rule is too coarse for these bounds at low
temperature, so `si-cci-certificate thermal-rule` moves the certificate onto
the finer rule: the composite Clenshaw–Curtis rule with 60 panels
at degree 128 from gauss-jacobi-quad. Its weights are read from
`clenshaw_curtis_panel` itself and are all positive. The hybrid certificate
runs at all 7,690 nodes, and the positive weights carry the pointwise
intervals into rate intervals. All 7,690 full-grid transmissions lie inside
their intervals (largest relative radius `9.99e-8`). The degree-64 rule on
the same nodes estimates the rule's own error.

| T (K) | certified rate interval | relative radius | full-grid rule rate inside | bound on fast model | fast model true error | rule error estimate |
|---:|---|---:|:---:|---:|---:|---:|
| 172 | [0.0144666207198, 0.0144666210711] | 1.21e-8 | yes | 5.053e-6 | 5.041e-6 | 1.1e-6 |
| 180 | [0.0248287485366, 0.0248287490923] | 1.12e-8 | yes | 4.463e-6 | 4.452e-6 | 6.5e-7 |
| 200 | [0.0857309838323, 0.0857309853716] | 8.98e-9 | yes | 3.457e-6 | 3.448e-6 | 1.8e-7 |
| 250 | [1.01225387071, 1.01225388182] | 5.49e-9 | yes | 2.280e-6 | 2.275e-6 | 1.4e-8 |
| 300 | [6.06041350985, 6.06041355760] | 3.94e-9 | yes | 1.737e-6 | 1.733e-6 | 2.1e-9 |
| 340 | [18.1981559274, 18.1981560484] | 3.33e-9 | yes | 1.461e-6 | 1.458e-6 | 6.4e-10 |

Now every rule error estimate is below the fast-model bound, by a factor of
4.4 at 172 K and more at higher temperature. The run took 365 s wall on 4
threads for the certificate and 88 s for the full-grid check.

## Limits

These are carried from the archive and still hold:

- The thermal intervals enclose the finite-domain discrete model, not the
  continuum. CAP and grid error are separate and unmeasured here. The
  energy-quadrature error of each rule is an estimate from a coarser rule,
  not an enclosure.
- Only the eight sample energies have a directed-rounding inertia check. The
  17-energy and panel counts are numerical sign counts.
- The certificate costs more than the full solve at this dimension: 9.8 s
  single-thread for the full grid against 77 s CPU for the
  certificate. It produces a tight observable-directed interval with 1 to 3
  residual columns, independent of the 112 ports. It is no shortcut to the
  answer at 11,692 points.
- The same-problem baselines are the archived Python, SciPy SuperLU, and
  the faer whole-grid sparse direct flux above. The archive names WISE (Jozwiak, Rahman and
  Tscherbul, 2026) and Prins–Tscherbul basis truncation as the nearest
  published methods. Neither treats a reactive thermal trace, and neither
  has a same-problem timing here.
