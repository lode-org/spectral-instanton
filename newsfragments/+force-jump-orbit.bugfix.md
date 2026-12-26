The `rate` command no longer refuses a bent orbit with `cosine_limit` because
the force of the surface jumps along it, as for D + CH4 at 36 K on the CBE
surface, where the methyl group passes through its plane. The residual of such
an orbit falls so slowly that it would need about 20,000 cosines. The search
now also accepts the orbit when twice the cosines move it by less than its
tolerance, which 384 cosines do there. Orbits on a smooth stretch of a surface
keep their rates. The effect of the jump itself on the rate is in no bar.
