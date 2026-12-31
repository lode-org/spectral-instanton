The bar of a rate now holds what a jump of the force does to it, where the orbit
crosses the crease of a surface or turns round close to it, as for D + CH4 at
36 K on the CBE surface. The determinant does not see the jump. The new field
`stopping_bar.force_jump` and the CSV column `bar_force_jump` print the part. On a
model with a bent path and a jump of 8 % of the largest gradient, the exact rate
was up to 0.46 in `ln_kappa` away from the rate, with a bar of 0.04. On a smooth
surface rates and bars stay as they were, and the search takes 1 to 3 % of the
calls of a row.

Every route of the orbit search now accepts an orbit whose residual falls slowly
because the force jumps, once more cosines hardly move the orbit. Before, only
the bent orbits next to a soft bend did, and the others were refused with
`cosine_limit`.
