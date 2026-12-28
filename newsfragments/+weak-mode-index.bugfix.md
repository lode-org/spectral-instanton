`production_prefactor` returned a determinant for an orbit with a second,
weakly unstable mode, and `si-gpridge-cpmd --ladder` and `--cbe` printed it. The
count of negative modes compared an angle with fixed limits, and the angle
depends on the unit of time: in atomic units at 79 K a second mode below about
160i cm-1 was missed, and an orbit with noise in its forces could be refused
with an index of two. The count now takes the period as its unit of time. The
two commands name the temperature and the index of a refused rung and exit with
status 2, and `ladder.json` is written after every rung, so it keeps the rungs
before the refused one.
