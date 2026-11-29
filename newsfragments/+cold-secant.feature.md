`cold_ln_kappa_with_curvature` adds an opt-in curvature schedule to the cold path.
`ColdCurvature::Products` is the default path bit for bit.
`ColdCurvature::Secant(NodalUpdate::Powell | Bofill)` replaces the Krylov surface products of the continuation with per-node secant curvature blocks updated by `rgmin::secant` from gradients alone.
It then takes the surface curvature once on a uniform grid and returns one bordered Hill determinant whose index is the negative count of a FEAST window of the Hill spectrum.
Its bar adds the Hill tail, the one-sided curvature spread and an eigenvalue resolution term, and an unresolved kept eigenvalue is the typed refusal `SiError::UnresolvedHillMode`.
Proton 150 and 100 K and H + CH4 300 K meet their referees; malonaldehyde through the rgpot xtb engine returns product rates at 250 and 200 K, sector refusals at 150 and 100 K, and Powell bar refusals at 250, 200, 150, and 100 K.
`si-malonaldehyde-rgpot` takes `--temperature` and `--schedule`.
