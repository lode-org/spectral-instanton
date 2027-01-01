A rate was `ok` with an error that was too small where the softest direction across the orbit
is harmonic and a stiffer one ends at a wall or softens. The `rate` command looked at the
next direction only below twice the curvature of the softest one. It now goes on to stiffer
ones until one needs an integral, and integrates over that one. `soft_direction.other_shift`
is the sum over the others. Such a row takes about three times as many calls of the surface.
