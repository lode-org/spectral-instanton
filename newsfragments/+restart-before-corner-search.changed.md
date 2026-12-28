A row that starts again with a shorter step of its Hessian-vector products now does so before the search for a corner of the curvature and before the error of the first step is measured. Both belong to products that the row no longer uses, so it needs fewer force calls.

With `strictness = "certified"` such a row also starts again where the different steps passed for noise of the forces. It was `noise-limited` with a bar of about 1e-4 instead, although the shorter step gives a bar of about 1e-6.
