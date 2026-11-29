`cold_ln_kappa_with_curvature` adds an opt-in curvature schedule to the cold path.
`ColdCurvature::Products` is the default path bit for bit.
`ColdCurvature::Secant(NodalUpdate::Powell | Bofill)` replaces the Krylov surface products of the continuation with per-node secant curvature blocks updated by `rgmin::secant` from gradients alone.
It then takes the surface curvature once on a uniform grid and returns one bordered Hill determinant whose index is the negative count of a FEAST window of the Hill spectrum.
Its bar adds the Hill tail, the one-sided curvature spread and an eigenvalue resolution term, and an unresolved kept eigenvalue is the typed refusal `SiError::UnresolvedHillMode`.
Proton 150 and 100 K and H + CH4 300 K meet their referees; malonaldehyde through the rgpot xtb engine returns bar refusals with uncertified rates at 250 to 100 K with 2.6 to 4.4 times fewer engine forces than the default path.
`si-malonaldehyde-rgpot` takes `--temperature` and `--schedule`.
