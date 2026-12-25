With differenced Hessian-vector products, the bar of a rate on an rgpot engine
now contains an estimate of what the step of the differences does to `ln_kappa`.
`stopping_bar.products` and the new last CSV column `bar_products` print it. It
is zero with exact products. The estimate adds at most 3 % to the force calls of
a row, or products at three points of the orbit where that is more.
