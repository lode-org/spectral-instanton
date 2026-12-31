The `rate` command gives rates on the Corchado 2009 (CBE) surface of H + CH4
below 57.52 K, where the straight orbit has Morse index 3 on that surface and
was refused. CCSD(T) energies keep the straight orbit stable at 55 K, so this
belongs to the CBE surface and not to the reaction. The returned `ln_kappa` is integrated over the soft bend. The
Gaussian value of one bent orbit is printed beside it and is not multiplied by
three. At higher temperatures `ln_kappa` is unchanged and the integrated rate
is printed beside it. The new `formula` field names the formula behind
`ln_kappa`, which jumps where the formula changes. `bend_integral = false`
turns the integral off, which saves most of the run time.
