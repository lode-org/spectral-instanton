`rate` with `determinant = "interpolated"` goes on where the step of the differenced Hessian-vector products alone keeps a rate from its target. The points of such a row settle, and the error of the step was added to the bar after the target had been checked. The row now starts again with a quarter of the step, and keeps its first rate where the shorter step gives no smaller bar. A step that you set with `hvp_step_bohr` stays as it is.

`stopping_bar.above_target` names the step in such a row. It named noise of the forces before.
