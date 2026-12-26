With differenced Hessian-vector products, the bar of a rate on an rgpot engine
now contains an estimate of what the step of the differences does to `ln_kappa`.
`stopping_bar.products` and the new CSV column `bar_products` print it. It
is zero with exact products. The estimate adds about 9 % to the force calls of
a row, and up to a fifth where the determinant converges on few grids.
