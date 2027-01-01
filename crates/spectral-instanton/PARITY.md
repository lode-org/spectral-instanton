# Parity

The [Python reference](https://github.com/HaoZeke/spectral_instanton_repro/tree/v1.0.0/scripts/si/src)
contains the numerical routines for these comparisons. The original dumps
use the source tree at `f3d89957261229909eb3720ae1305c6c7648a8fa`.

The dumps were made with that tree, NumPy 1.26.4, and SciPy 1.14.1.
CBE uses `build/libcbe.so` (built from `cbe-surface/` via `--features cbe-surface`, using the i-PI 3.3.1 analytic gradient with the unit of its energy).
Its reference was made again after that unit was corrected, with version 1.0.0 of the reproducibility package.

```
cd crates/spectral-instanton
cargo test --release --test parity -- --nocapture
```

v2 keeps that bar. The bordered cosine Newton is still the host path
behind `find_instanton`; its loop is `rgmin::chord`. The rgmin action
step, the skin list, and the ring list are not on this path.

Orbit, action, and double-well parity use `|rel| <= 1e-10`. CBE kappa
compares two Hessian conventions: Rust uses the forward-mode derivative of
the analytic gradient, while the Python reference uses a centred difference
of that gradient with `HESS_STEP`. The test measures that convention gap and
the centred-difference truncation from the `h` and `2h` results instead of
assigning a fixed tolerance. A serial Netlib release run printed:

| case | quantity | `|rel|` |
| --- | --- | --- |
| CBE 300 K | coefficients | 1.893e-14 |
| CBE 300 K | action | 2.382e-14 |
| CBE 300 K | complex-step kappa against Python | 1.100e-9 |
| CBE 300 K | finite-difference kappa against Python | 3.199e-10 |
| CBE 300 K | `h` versus `2h` truncation estimate | 6.544e-10 |
| CBE 300 K | complex-step versus finite-difference convention | 7.803e-10 |
| double well V0 = 1 | phi2 | 4.547e-13 |
| double well V0 = 1 | splitting | 2.273e-13 |
| double well V0 = 2 | phi2 | 1.705e-13 |
| double well V0 = 2 | splitting | 8.527e-14 |
| double well V0 = 0.5 | phi2 | 1.705e-13 |
| double well V0 = 0.5 | splitting | 8.524e-14 |
| double well V0 = 0.25 | phi2 | 4.547e-13 |
| double well V0 = 0.25 | splitting | 2.275e-13 |

| case | quantity | Python |
| --- | --- | --- |
| CBE 300 K | kappa | 9.712419546324634 |
| CBE 300 K | Rust complex-step kappa | 9.712419535639299 |
| CBE 300 K | action | -0.13982931477564864 |
| CBE 300 K | coefficients | `testdata/cbe300_coeff.f64`, 16 by 18 |
| double well, every V0 | phi2 | 0.2604166939937343 |
| double well V0 = 2 | splitting | 4.392352973546909e-08 |
| double well V0 = 1 | splitting | 3.8614452168958465e-04 |
| double well V0 = 0.5 | splitting | 3.0445190875567258e-02 |
| double well V0 = 0.25 | splitting | 2.2732416995271787e-01 |

CBE also checks the saddle energy, the first Hessian row, cosine count 16,
Hill modes 18, 128 samples, and the call counts 757 / 565 / 226.
The double well checks Hill modes 95 and 512 samples.
The double-well digits are the closed cotangent pair sum in `scripts/si/src/hill.py` of the reproducibility package.
The previous integral tail locked phi2 `0.26041669386977417`, and splittings
`3.8614452178148835e-04`, `4.3923529745923037e-08`, `3.0445190882813316e-02`,
`2.2732417000682176e-01` at V0 = 1, 2, 0.5, 0.25.
Forcing that integral path reproduces those digits to about `5e-13` relative.
The closed sum moves phi2 by `4.76e-10` relative.

`|rel|` for a coefficient vector is the largest absolute gap divided by
the largest absolute Python coefficient. The test log prints each ratio.

## Recorded CBE data

`data/cbe-analytic.json` and `data/cbe-rate.json` are immutable benchmark
records, not parity references. Their host blocks identify commits
`bc5708ba1ac972614c4df5b66525223543649049` and
`3081ec8864f3ccc025c585fc03f01cdb0cf45b04`, respectively, and both were
recorded before the complex-step Hessian product and the closed exterior Hill
sum. Their `9.712425807727639` value therefore remains the result of the
recorded central-difference/integral-tail run. The live parity oracle is
`testdata/cbe300_ref.json`; mixing either archived data value into that oracle
would erase both provenance changes.

## Bead extrapolation rule

A primitive symmetric-Trotter bead ladder is fitted in
`x = P^-2`. With two resolved levels, report the linear intercept
`L(P) = L_inf + a x`; with at least three, also form
`L(P) = L_inf + a x + b x^2`. The intercept is labelled an **estimate**, not
an enclosure. The change between nested intercepts and the largest fit
residual are reported separately; neither becomes a rigorous error bar unless
the input values already carry propagated enclosures and a remainder bound for
the omitted even-power term is supplied.
