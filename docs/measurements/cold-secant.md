# Cold secant schedule

`cold_ln_kappa_with_curvature(.., ColdCurvature::Secant(update))` runs the cold continuation with one mass-weighted `d x d` secant curvature block per chirped node in place of surface Hessian products.
It then takes the surface curvature once on a uniform grid and evaluates one bordered Hill determinant.
Energies that do not fit the gradients, along the orbit or between it and the saddle, are added to its bar or refused, as on the default path.
`ColdCurvature::Products` is the default path.
The default Hill spectrum is the dense eigensolver.
The 150 K and 100 K proton secant rows and the nodal model rows were measured on one thread of reference BLAS 3.12.0 and reference LAPACK 3.12.0 (`libblas3` and `liblapack3` 3.12.0-3build1.1).
Those proton rows use the opt-in FEAST Hill window.
The 150 K and 100 K products rows were measured with the same libraries on develop commit `5a6ccd46`, with the default route.
The H + CH4 rows were measured with the same libraries on this series over develop commit `be75a873`.
The H + CH4 products row uses the default route and the two secant rows use the FEAST window.
The 50 K bar and the 30 K outcome were recorded with that FEAST window on OpenBLAS.
The other rows, and the gradient and HVP counts at 50 K and 30 K, were recorded on base commit `31fc7631` with the dense Hill spectrum.
The gradient counts of the 100 K secant rows and of the H + CH4 rows were measured again with the gradients between the saddle and the orbit, 3 in each.
The malonaldehyde rows are the status lines `si-malonaldehyde-rgpot` prints.
Proton and H + CH4 temperatures are `pre_codata_kelvin(T)`.
Malonaldehyde temperatures are raw kelvin, as the driver uses.
The 150 K and 100 K proton values are the code-owned `PROTON_PINS`.
The 20 K and 10 K proton GY values are `PROTON_GY_REFEREES`, the independent referees.

## Proton (CoupledWell), default certification

| T (K) | schedule | ln kappa | bar | tabulated distance | gradients | HVP count | outcome |
|---:|:---|---:|---:|---:|---:|---:|:---|
| 150 | products | `1114.3970944054` | `6.00e-5` | `1.17e-7` | 2109 | 6758 | rate |
| 150 | Powell | `1114.3970945063` | `5.03e-5` | `1.57e-8` | 3447 | 1028 | rate |
| 150 | Bofill | `1114.3970945081` | `5.03e-5` | `1.39e-8` | 3373 | 1028 | rate |
| 100 | products | `2150.6218435743` | `6.77e-5` | `2.97e-8` | 2957 | 20817 | rate |
| 100 | Powell | `2150.6218439971` | `5.87e-5` | `4.53e-7` | 7457 | 2052 | rate |
| 100 | Bofill | `2150.6218459925` | `7.30e-5` | `2.45e-6` | 7358 | 2052 | rate |
| 50 | Powell | | `2.24e-1` | | 7827 | 8196 | bar refusal |
| 30 | Powell | | | | 8903 | 8196 | `UnresolvedHillMode` |
| 20 | products | | | | 12476 | 106712 | `Index { 1, 0 }` |
| 20 | Powell | | | | 18014 | 16388 | `UnresolvedHillMode` |
| 10 | products | | | | 16271 | 215637 | `Index` (Netlib) or sector (OpenBLAS) |
| 10 | Powell | | | | 26722 | 32772 | `UnresolvedHillMode` |

The secant search spends zero surface products during the Newton solve.
The HVP count is the saddle products plus one curvature product for each vibrational direction on each distinct node of the uniform grid (`nq/2 + 1` nodes).
On the proton the saddle share is 2 and the grid share is `2 * (nq/2 + 1)`, which accounts for the recorded counts 1028, 2052, 8196, 16388, and 32772.
On H + CH4 the grid share is `18 * 129 = 2322` and the remaining 12 products are the vibrational count.
On malonaldehyde the grid share is `27 * 129 = 3483` or `27 * 257 = 6939` and the remaining 21 products are the vibrational count.
The secant rows need more gradients than the product path because the Newton model is a secant model.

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
| products | `2.2734054462` | `6.13e-5` | `1.12e-8` | 997 | 4427 |
| Powell | `2.2734053085` | `5.31e-5` | `1.27e-7` | 932 | 2334 |
| Bofill | `2.2734047075` | `8.86e-5` | `7.27e-7` | 823 | 2334 |

The comparison is `2.2734054350`, the shooting referee of `cbe_300k_agrees_with_the_shooting_referee_inside_its_bar`.
That referee was `2.27340607912810677` on the surface with the rounded unit of its forces, and the exact unit moves it by `-6.441e-7`.
The FEAST window holds 45 values here.
Some of them lie closer together than twice the Weyl radius, so the matching radius is Kahan's bound.

## Malonaldehyde (rgpot libxtb engine, Richardson HVP)

Engine forces include four per HVP.
The Powell rows were recorded before that schedule compared the energies with the gradients, which takes up to 63 engine forces more.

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

## Nodal model discrepancy

The secant blocks are measured against the surface curvature, and the model Jacobian against the product Jacobian, on fixed probes.
`accept_nodal_model_bar` adds the two suprema with upward rounding.
An exact sum stays unchanged.
A sum above `1e-4` in ln kappa is `SiError::UncertifiedNodalModel`.
That is the model measurement.
The Hill rate is a different bar, and a 150 K Powell rate can certify while this model bar stays above the limit.
The fields record the block supremum, the Jacobian supremum, the upward sum, and the limit.

| T (K) | schedule | block | Jacobian | model bar | label |
|---:|:---|---:|---:|---:|:---|
| 150 | Powell | `8.333630e-2` | `2.853796e-4` | `8.362168e-2` | uncertified |
| 150 | Bofill | `7.350812e-2` | `2.377745e-4` | `7.374590e-2` | uncertified |
| 100 | Powell | `1.749700e-3` | `1.938483e-4` | `1.943548e-3` | uncertified |
| 100 | Bofill | `4.993295e-4` | `1.923754e-5` | `5.185671e-4` | uncertified |
