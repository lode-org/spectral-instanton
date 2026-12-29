# One rate for two passes that lie next to each other

This note derives the rate in `crates/spectral-instanton/src/two_passes.rs`,
which the `rate` command uses where the saddle has a second pass or a shoulder
beside it. Units have \(\hbar=1\), and all coordinates are mass-weighted.

## What fails

The rate of an orbit has every mode across it harmonic. Let \(y\) be the
direction from one pass to the other. Between the passes the surface has a
ridge, so the potential along \(y\) is a double well, or a well with a flat
place in its side.

- The orbit over the first pass has one negative mode at first. Where it meets
  a path with two negative modes, its softest positive mode goes to zero and
  its rate diverges. On the colder side of this fold there is no such orbit.
- The orbit over the second pass is another stationary point of the same
  integral. Its rate belongs to its own valley only.
- Neither of them, nor their sum, is the rate when the ground level of the
  motion along \(y\) lies near or above the ridge. The two valleys are one wide
  pass then.

## The integral that keeps one coordinate

Split the coordinates into \(y\) and all others \(z\). The straight line from
the first pass to the second place is \(y\), in the frame in which the second
geometry is laid onto the first. The partition function over closed paths is

\[
Z=\oint\mathcal{D}z\;e^{-\frac12\oint|\dot z|^2d\tau}\;
\operatorname{Tr}\,\mathcal{T}\exp\Bigl(-\oint H_y[z(\tau)]\,d\tau\Bigr),
\qquad H_y[z]=-\tfrac12\partial_y^2+V(y,z).
\]

The trace is a number for each path \(z(\tau)\), so this is an integral over
\(z\) alone with the action

\[
S[z]=\tfrac12\oint|\dot z|^2\,d\tau-\ln\operatorname{Tr}\,\mathcal{T}
\exp\Bigl(-\oint H_y[z(\tau)]\,d\tau\Bigr).
\]

Nothing is approximated up to here. The steepest descent is then taken in
\(z\), as for any orbit. The first variation is the mean force
\(-\ddot z+\langle\partial_zV\rangle_\tau=0\), and the second one is

\[
\frac{\delta^2S}{\delta z(\tau)\,\delta z(\tau')}=
\bigl[-\partial_\tau^2+\langle\partial_z^2V\rangle_\tau\bigr]\delta(\tau-\tau')
-\bigl\langle\partial_zV(\tau)\,\partial_zV(\tau')\bigr\rangle
+\langle\partial_zV\rangle_\tau\langle\partial_zV\rangle_{\tau'} .
\]

All means are over the motion along \(y\) in the field of the path. The last two
terms are nonlocal in time: the motion along \(y\) answers to a push at
\(\tau'\) with a changed force at \(\tau\).

For a potential that is harmonic in \(y\), with a coupling that is linear in it,
integrating \(y\) out is exact and gives the rate of the usual orbit. Where the
orbit of one valley ends, \(S\) has no fold, because the double well has a
single thermal state with weight in both valleys.

## The rate

The path has one negative mode and one zero mode, the shift in time. With
\(W=\oint|\dot z|^2d\tau\) and the determinant without the zero mode,

\[
k\,Q_\mathrm{r}=\sqrt{\frac{W}{2\pi}}\;
\frac{e^{-S}}{\sqrt{|\det{}'\,\delta^2S|}} ,
\]

which the code divides by the rate of classical motion over the first saddle,
\(e^{-\beta V^\ddagger}/(2\pi\beta)\) times the partition function of its
vibrations. \(\kappa\) is the ratio. The means of the rigid motions over the
period are held fixed and give the volume of the rotations of the mean geometry
over that of the saddle.

Time is cut into 48 and 96 steps, for path and saddle alike. The error of the
steps is of second order and is removed by extrapolation from both. The trace
along \(y\) is a product of matrices on a grid. Passes more than 50 grid points
apart are nearly classical along \(y\) and take fewer steps, as many as the
fastest vibration of the saddle needs.

## Through the crossover

The path \(z(\tau)=\text{const}\) is stationary at every temperature. Its lowest
eigenvalue in the first Matsubara frequency vanishes at the crossover
\(\beta_c\) of the *shared* motion, which is not that of the first saddle. The
connection in `uniform-crossover.md` then holds with the constant path as the
saddle and with the path above as the orbit:

\[
\ln\kappa=\ell(\beta)+\ln\kappa_\mathrm{uniform}(\beta/\beta_c;\Delta S,\Delta E,k).
\]

\(\ell\) is the rate over the constant path with a classical unstable mode. It
holds that the second valley adds states and that the pass can lie lower there.
\(\Delta S\) and \(\Delta E\) are the differences of action and energy between
the constant path and the orbit.

Towards \(\beta_c\) the orbit gets small and its determinant is hard to
calculate. From \(\beta/\beta_c=1.35\) down, and above the crossover, the
uniform rate therefore takes \(\Delta S\), \(\Delta E\) and \(k\) from paths at
1.35 and 1.2. Its value goes from the one at 1.35 to the mean of both, and half
of their difference is in the bar. \(\ell(\beta)\) is calculated at the
temperature itself.

## Which places count

A second saddle always counts. A shoulder does not end the orbit, but the
harmonic mode misses the room that it adds. Follow the floor of the valley from
the saddle along \(y\). Let \(\lambda\) be its least curvature, \(\lambda_0\)
that at the saddle and \(E\) the energy of the place above the saddle. The
share of the new rate is

\[
s=\Bigl[1-\frac{\lambda}{\min\bigl((2\pi/\beta)^2,\lambda_0/2\bigr)}\Bigr]_0^1
\;\Bigl[4-\frac{E}{k_BT+\frac12\sqrt{\lambda_0}}\Bigr]_0^1 ,
\]

with both brackets cut at 0 and 1. The first says that the place is flat for the
motion in the imaginary time \(\beta\), or much softer than the saddle. The
second says that the motion gets there: the weight of a place at three times
the thermal and zero-point energy is about \(e^{-3}\). A second saddle has 1
for the first bracket. The row has

\[
\ln\kappa=s\,\ln\kappa_\mathrm{new}+(1-s)\,\ln\kappa_\mathrm{orbit},
\]

so nothing jumps when the surface changes from a second saddle to a shoulder
and to none. The share depends on the surface and the temperature, not on the
orbit that led there.

A floor can turn so much that the place of least curvature moves on with every
new direction to it. The place on the line along the closest mode of the saddle
is taken then.

## What is left out

- The other motions are in steepest descent. On exactly solved models and on
  three-atom molecules this rate is 0.1 to 0.35 too low in \(\ln\kappa\), and
  the most near the crossover. The bar has this and the value does not.
- A mode softer than the barrier is harmonic, as in the rate of the orbit. What
  its own potential does at the saddle is measured without its part along
  \(y\), and is in the bar where the rate of the orbit has it there.
- A third pass beyond the second is refused.
- The direction \(y\) is a straight line. Another choice changed the rates by
  0.01 to 0.05, which is in the bar.
- A bend that goes through the straight molecule has a second pass that is the
  first one turned round. It needs the angle as its coordinate, and this rate
  leaves it alone. The search for a second place ends at the straight molecule. A
  shoulder before it counts, and a floor that only gets flatter up to it has none.
  A linear saddle has no search.
