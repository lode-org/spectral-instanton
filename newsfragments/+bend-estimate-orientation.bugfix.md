`bend_estimate`, which decides whether `rate` integrates over a soft bend,
changed with the orientation of the molecule: for H + CH4 on the CBE surface at
300 K it was −0.081 or −0.077, and at 100 K −0.40 or refused. It followed the
bend in one direction only, and the action changes with the direction. It now
goes both ways, on a ring that also resolves the bonds at the ends of the path,
and gives −0.071 and −0.581 in every orientation. At 100 K it was also 0.19 from
the integral, because its rule holds for a nearly harmonic bend only. It is now
0.005 off. `bend_estimate.bar` has its error below the crossover, which was null
there, and the choice of the integral takes that error into account. The
estimate takes two to three times as many products as before, so a row that goes
without the integral takes 25 to 60 % more calls in all. No recommended rate
changed for H + CH4, CH3 + H2 and CD3 + H2 from 300 to 100 K.
