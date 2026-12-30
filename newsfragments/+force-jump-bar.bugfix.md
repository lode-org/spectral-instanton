A rate now says what a jump of the force does to it, where the orbit crosses the
crease of a surface or turns round close to it, as for D + CH4 at 36 K on the
CBE surface. The Hessians do not show the jump. `stopping_bar.force_jump` and
the CSV column `bar_force_jump` have what stays open in the instanton rate
itself. `stopping_bar.jump_fluctuations` has what the fluctuations do to the
exact rate where they reach a crease that the orbit does not cross. It is the
larger of 1.5 times the first order and the first order of fluctuations that are
15 % wider, which counts where the orbit stays one to two widths away. A place
that no fluctuation reaches because the energy rises too fast on the way adds
nothing. The instanton rate leaves that out, so it is in `recommended.bar` and
not in `stopping_bar.total`, and a warning says where it is the larger one. The
CSV columns `bar_jump_fluctuations` and `bar_jump_next_order` have the two
numbers beside the bar. On a model with a bent path and a jump of 8 % of the
largest gradient, it was up to 0.46 in `ln_kappa`, with a bar of 0.04. On a
smooth surface rates and bars stay as they were, and the search takes at most a
few hundred calls of the forces for each orbit.

Every route of the orbit search now accepts an orbit whose residual falls slowly
because the force jumps, once more cosines hardly move the orbit. Before, only
the bent orbits next to a soft bend did, and the others were refused with
`cosine_limit`.
