# Cold secant schedule

`cold_ln_kappa_with_curvature(.., ColdCurvature::Secant(update))` runs the cold continuation with one mass-weighted `d x d` secant curvature block per chirped node in place of surface Hessian products.
It then takes the surface curvature once on a uniform grid and evaluates one bordered Hill determinant.
`ColdCurvature::Products` is the default path.
The secant proton rows at 150 K and 100 K, the 50 K bar, the 30 K outcome and the secant H + CH4 rows were recorded with the FEAST Hill window on OpenBLAS.
The other rows, and the gradient and HVP counts at 50 K and 30 K, were recorded on base commit `31fc7631` with the dense Hill spectrum.
The malonaldehyde rows are the status lines `si-malonaldehyde-rgpot` prints.
Proton and H + CH4 temperatures are `pre_codata_kelvin(T)`.
Malonaldehyde temperatures are raw kelvin, as the driver uses.
The 150 K and 100 K proton values are the code-owned `PROTON_PINS`.
The 20 K and 10 K proton GY values are `PROTON_GY_REFEREES`, the independent referees.

## Proton (CoupledWell), default certification

| T (K) | schedule | ln kappa | bar | referee distance | gradients | HVP count | outcome |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 150 | products | `1114.3970944337` | `5.24e-5` | `8.8e-8` | 2122 | 9341 | rate |
| 150 | Powell | `1114.3970945176` | `5.02e-5` | `4.4e-9` | 3593 | 1028 | rate |
| 150 | Bofill | `1114.3970942433` | `5.09e-5` | `2.8e-7` | 5992 | 1028 | rate |
| 100 | products | `2150.6218435743` | `5.44e-5` | `3.0e-8` | 3007 | 26193 | rate |
| 100 | Powell | `2150.6218439971` | `5.26e-5` | `4.5e-7` | 7357 | 2052 | rate |
| 100 | Bofill | `2150.6218459925` | `5.67e-5` | `2.45e-6` | 7258 | 2052 | rate |
| 50 | Powell | | `2.24e-1` | | 7827 | 8196 | bar refusal |
| 30 | Powell | | | | 8903 | 8196 | `UnresolvedHillMode` |
| 20 | products | | | | 12476 | 106712 | `Index { 1, 0 }` |
| 20 | Powell | | | | 18014 | 16388 | `UnresolvedHillMode` |
| 10 | products | | | | 16271 | 215637 | `Index` (Netlib) or sector (OpenBLAS) |
| 10 | Powell | | | | 26722 | 32772 | `UnresolvedHillMode` |

The secant search spends zero surface products during the Newton solve.
Every HVP of a secant row is two at the saddle plus the final curvature pass.
It needs more gradients than the product path because the Newton model is a secant model.

At 50 K the resolution term, sized by the removed time-translation mode widened by the matching radius, puts the bar at `0.224`.
At 30 K the lower bound on the smallest kept magnitude is `-2.1e-13`, which is not above `η = 4.7e-13`.
That 30 K row is `SiError::UnresolvedHillMode`.
`hill-oracle.md` records the dense diagnostic reproducing 50 K and failing from 20 K downward.
It does not record this 30 K bound.
The 20 K and 10 K Powell rows were not rerun with the FEAST window.
Their Hill orders are 32770 and 65538, and FEAST factors the dense matrix at eight complex shifts.
One complex factor at order 65538 takes 69 GB, and the 20 K run was stopped before it finished.

## H + CH4 (CbePes), 300 K

| schedule | ln kappa | bar | referee distance | gradients | HVP count |
|:---|---:|---:|---:|---:|---:|
| products | `2.2734049449` | `5.25e-5` | `1.13e-6` | 827 | 6272 |
| Powell | `2.2734059501` | `5.41e-5` | `1.29e-7` | 915 | 2334 |
| Bofill | `2.2734053520` | `8.81e-5` | `7.27e-7` | 806 | 2334 |

The referee is the i-PI literature value `2.27340607912810677`.

## Malonaldehyde (rgpot libxtb engine, Richardson HVP)

Engine forces include four per HVP.

| T (K) | schedule | ln kappa | bar | engine forces | HVP count | outcome |
|---:|:---|---:|---:|---:|---:|:---|
| 250 | products | `2.423773879020` | `5.98e-5` | 38183 | 9400 | rate |
| 250 | Powell | | `1.48e-3` | 14649 | 3504 | bar refusal |
| 200 | products | `2.868893030773` | `5.07e-5` | 51911 | 12777 | rate |
| 200 | Powell | | `1.46e-3` | 15143 | 3504 | bar refusal |
| 150 | products | | | 99814 | 24700 | sector refusal, level 6 |
| 150 | Powell | | `1.83e-3` | 29018 | 6960 | bar refusal |
| 100 | products | | | 134254 | 33225 | sector refusal, level 6 |
| 100 | Powell | | `3.22e-3` | 30297 | 6960 | bar refusal |

A bar refusal returns `Err(SiError::Runtime)` with the bar, and the row leaves ln kappa blank.
`si-malonaldehyde-rgpot` prints `status=refused` and the error text for those rows.
The bar is dominated by the eigenvalue resolution term, sized by the seven removed zero modes, which reach `3e-10` under the differenced curvature.

## Strict certification

The strict secant rows refuse at 150 and 100 K.
The fixed-beta Newton step from the secant model leaves the merit above the strict residual target (`5e-9`).
The strict target needs the Newton contraction of the exact Jacobian.
