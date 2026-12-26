A run on an rgpot engine that reports an exact Hessian-vector product now uses
it. `hvp`, in `[pes]` and in the true surface of `gpridge`, selects the products
instead: `"exact"`, `"four-call"` differences of forces (as before, and still
used where the engine has no product of its own) or `"two-call"` differences,
which nearly halve the force calls. `hvp_step_bohr` sets the displacement of a
difference. The report names the method and the step, and `exact_hvps` counts
the exact products apart from the force calls.
