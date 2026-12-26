`cold_ln_kappa_with_curvature` adds an opt-in curvature schedule to the cold path.
`ColdCurvature::Products` is the default path bit for bit.
`ColdCurvature::Secant(NodalUpdate::Powell | Bofill)` replaces the Krylov surface products of the continuation with per-node secant curvature blocks updated by `rgmin::secant` from gradients alone.
It then takes the surface curvature once on a uniform grid and returns one bordered Hill determinant.
The Morse index is the negative count of the Hill spectrum with the rigid and phase modes removed, and of the bordered factorization.
The spectrum is the dense eigensolver unless `CertifyOptions::feast_hill` selects the FEAST window.
Its bar adds the Hill tail, the sum of both one-sided curvature gaps and an eigenvalue resolution term, and an unresolved kept eigenvalue is the typed refusal `SiError::UnresolvedHillMode`.
`accept_nodal_model_bar` returns `SiError::UncertifiedNodalModel` when the upward sum of the block and Jacobian discrepancies is above `1e-4` in ln kappa.
That is a measurement, and the Hill rate is a different bar.
Proton 150 and 100 K lie inside their bars around the code-owned CoupledWell pins.
H + CH4 at 300 K lies inside its bar around the code-owned i-PI pin.
The Powell schedule refuses at 30 K with `SiError::UnresolvedHillMode`, above the 20 K and 10 K proton GY referees.
Malonaldehyde through the rgpot xtb engine returns product rates at 250 and 200 K, sector refusals at 150 and 100 K, and Powell bar refusals at each 50 K step from 250 K down to 100 K.
`si-malonaldehyde-rgpot` takes `--temperature` and `--schedule`.
