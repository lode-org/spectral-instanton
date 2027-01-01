The `rate` command looks at the softest direction across the orbit at every
stiffness, and not only where it is much softer than at the saddle. A wall beside
a stiffer direction made rates too high that were called `ok`. A row that has only
the uniform rate gets the integral too, and is `ok` only where the direction was
measured. Where a second direction is nearly as soft, the one that needs the
integral gets it, and the size of the other one is in the bar. The new fields
`second_ratio`, `other_shift` and `integrates_second` of `soft_direction` say so.
A direction that turns like an internal rotation is not integrated, and such a row is
mostly `uncertain`. The fields `turns` and `other_turns` say so. Most rows take more calls of the surface.
Where the integral moves the rate by so much that the size of the orbit changes with it,
the bar has that beside the uniform rate too. Very steep walls had `ok` rates outside
their bar without it.
Beside a plain rate with the integral the bar also has what the other soft vibrations of
the saddle do, as `soft_direction.other_vibrations`. A warning says so where one of them is
too anharmonic for that.
