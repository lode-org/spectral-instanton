The shooting determinant of a molecule now has the right scale. When the rigid
motions were removed together with the motion along the orbit, every removed mode
was scaled as if its length were constant, which holds only for a translation.
The value also depended on the turning point at which the orbit began. For H + CH4
at 150 K it was -82.52, or -83.93 from the other end, in place of -88.86, a factor
of 567 in the rate.

These printed or returned wrong numbers in every release so far:
`si-gpridge-cpmd --cbe` (its `ln` and `ln det`), `si-gpridge-cpmd` with
`--hill-modes` above 1, the `stable_shooting` row of `si_cbe_hill_tail`, and
`production_prefactor`, `kink_prefactor`, `direct_prefactor`, `uniform_column` and
the two `_with_limit` functions when asked to remove more than one mode. Repeat
such runs. The `rate` command and `--rate`, `--ladder` and `--dft` of
`si-gpridge-cpmd` were never affected, and neither is any call that removes one
mode.
