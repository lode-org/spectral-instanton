# Remaining Chebyshev certificate work

This branch carries the interval Störmer sector determinant in `mpfr_sector.rs`, the Lobatto path in `cold.rs`, and the CoupledWell ellipse majorants in `doublewell.rs`. The returned interval is the finite Neville extrapolant.

The continuum remainder, what the finite time steps leave of the determinant at step zero, stays outside that interval. This holds for the interval only, which `cold_ln_kappa_hill` returns with the feature `certify_mpfr`. The error bar of the `rate` command contains the remainder and shows it as `stopping_bar.continuum_estimate`. That number is an estimate from the contraction of the Neville table and not a bound. A bound needs the derivatives of the Hessian along the orbit to be bounded, which so far only `CoupledWell` supplies.

The price of the Fourier harmonics that a Hill cutoff leaves out belongs to the Hill determinant in `hill.rs`. It is a different error and covers no part of this remainder.

## Still outside this branch

The Python certifiers and the measurement notes below remain to be applied by hand.

`BernsteinEllipse` keeps `rho` private. `LobattoCurvature` keeps its ellipse and tolerance private. Call `BernsteinEllipse::new` or `HillHessian::lobatto`. Read `rho` with `BernsteinEllipse::rho`, and read the Lobatto fields with `LobattoCurvature::ellipse` and `LobattoCurvature::tolerance`.

Keep the same rules: every new public function refuses a non-finite input or output with a specific `SiError`; no `.max(1.0)` floor; no `#[allow]`; no `Instant` and no timing claim; bars are summed; nothing is certified past `1e-4` in `ln kappa`. Tests match specific variants and exact values.

## Python certifiers

The CoupledWell majorants live in `doublewell.rs`. These certifier files remain outside this branch.

- `crates/spectral-instanton/src/doublewell/majorant_tests.rs`
- `certify/certify_hessian_majorants.py`, `certify/data/hessian-majorant-cases.json`, `certify/data/hessian-majorants.out`
- `certify/certify_coupled_well_determinant.py`
- `certify/data/coupled-well-425k-orbit-netlib.json`
- `certify/data/coupled-well-425k-orbit-openblas.json`
- `certify/data/coupled-well-425k-reference-f64mass.out`
- `certify/data/coupled-well-425k-reference.out`
- `certify/data/coupled-well-dump-inputs.patch`

## Stays deleted

`feat/rnext-r9` `cold.rs:10290` parses `"-4.06263827043792679553175"` and calls it a continuum referee. That literal is a regression pin. The only independent referees are the proton GY values at 20 K (`14647.750782643439461`) and at 10 K (`30268.254155744762329`). Leave that literal out of the tree. A replacement number is a regression pin and must be named as one.

## Docs, with the certificate

- `docs/measurements/cold-450k-regression.md`
- `docs/related/chebyshev-hvp.md`
- `docs/related/rgpot-complex-tau-hvp.md`
- `docs/specs/cheb-hessian-full-cert-spec.md`
- `newsfragments/+chebyshev-hvp.feature.md` (`newsfragments/+mpfr-chebyshev-hvp.feature.md` is already on this branch)
- the README passage that describes the determinant certificate

No measurement record on `develop` closes or rejects the Chebyshev HVP module. `docs/measurements/zeta-contour-18-closed.md` is a contour determinant that was never selected on CoupledWell.

`develop` already has `SiError::Acc1x`, `AmbiguousCrossing`, `InstantonCertificate`, `MorseDrift`, and `IndexDisagreement`. Later units add their variants beside those. The variants already on `develop` stay.
