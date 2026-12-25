`hvp` selects how Hessian-vector products are made on an rgpot engine, in
`[pes]` and in the true surface of `gpridge`: `"four-call"` (the default and
unchanged), `"two-call"`, which nearly halves the force calls of a run, or
`"exact"` for an engine with second derivatives of its own. `hvp_step_bohr` sets
the displacement of the first two. The report names the method and the step.
