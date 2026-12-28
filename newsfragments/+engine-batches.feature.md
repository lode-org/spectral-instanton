The `rate` command sends the points of an orbit to an rgpot engine in batches
where the engine reports that it answers many geometries in one call: the
gradients of a Newton step, the displaced points of the Hessian-vector products
along the orbit, those of a time step of the determinant, and those that
measure the noise of the products. H + CH4 at 300 K, with the orbits for the
crossover, takes 910 engine calls in place of 58 780 and gives the same
`ln_kappa`. An engine without batches gets the same calls as before. `batch` in
`[pes]` limits the number of geometries in one call, and
`evaluations.engine_calls` counts the calls. In the library,
`Pes::expect_products` tells a surface which Hessian-vector products come next.
