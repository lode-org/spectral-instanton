# Golden-rule instanton in the spectral basis

The rate is the weak-coupling instanton of Richardson, Bauer and Thoss,
J. Chem. Phys. **143**, 134115 (2015), doi:10.1063/1.4932361, Eqs. (50) and (51).
The inverted regime follows Heller and Richardson, J. Chem. Phys. **152**,
034106 (2020), doi:10.1063/1.5137823, by continuing the same orbit to a
negative segment duration. The measured comparisons are in
`docs/measurements/golden-rule.md`.

## Surfaces

A `DiabaticPair` holds two values of the existing `Pes` trait, a diabatic
coupling, \(\hbar\), the masses, and the period \(\beta\hbar\). The stored
`delta` is constant. `with_coupling_field` and, with a third rgpot scalar,
`from_rgpot_with_coupling` replace that constant by \(\Delta(x^\ddagger)\) in
the prefactor only. An rgpot evaluator is the same pair with `RgpotPes` on
each surface (`DiabaticPair::from_rgpot`, feature `rgpot`). The hopping
geometry is the stationary point of the two-surface action with the coupling
left out of the action. It is not a separate minimum-energy crossing search.

## Time split and the spectral orbit

\(\tau\) is the imaginary time spent on the reactant. The product segment lasts
\(\beta\hbar-\tau\). In the 2015 paper the symbol \(\tau\) is the product
time, so the paper's split is this \(\tau\) swapped with \(\beta\hbar-\tau\).
The action and the rate are unchanged by that swap.

Each segment is a bounce from the hop to a turning point and back. The
half-orbit uses
\[
\psi_k(\varphi)=\sin\bigl((k+\tfrac12)\pi\varphi\bigr),
\]
with \(\psi_k(0)=0\) and \(\psi_k'(1)=0\), so the path is pinned to the hop and
has a vanishing derivative at the turning point. The coordinate \(\varphi\) is
the quadrature variable. On the cosine basis it is the folded time fraction.
On the chirped basis, with width \(\sigma\) and \(h=1/\sigma\),
\[
s=\frac{1}{h}\operatorname{asinh}(\varphi\sinh h),\qquad
\frac{\mathrm{d}s}{\mathrm{d}\varphi}
=\frac{\sinh h}{h\sqrt{1+\varphi^2\sinh^2 h}}.
\]

The Euclidean action of one segment of signed duration \(\tau_n\) is the
round trip
\[
S_n=\int_0^1\left(
\frac{2m}{\tau_n}\left(\frac{\mathrm{d}x}{\mathrm{d}s}\right)^2
+\tau_n V_n(x)
\right)\mathrm{d}s.
\]
In the spectral coordinate that is
\[
S_n=\int_0^1\left(
\frac{2m}{\tau_n\,(\mathrm{d}s/\mathrm{d}\varphi)}
\left(\frac{\mathrm{d}x}{\mathrm{d}\varphi}\right)^2
+\tau_n V_n(x)\,\frac{\mathrm{d}s}{\mathrm{d}\varphi}
\right)\mathrm{d}\varphi.
\]
The integral is Gauss–Legendre on \([0,1]\), with the rule of
`quad::gauss_legendre_rule`. A negative \(\tau_n\) leaves the geometric path
unchanged, because the harmonic bounce depends on \(\tau_n\) through
\(\cosh\), and it changes the sign of both the kinetic term and the potential
term. That is the continuation \(S(\tau)=-S(-\tau)\) used in the inverted
regime. The total action is \(S=S_0+S_1\).

The quadrature order is the Hill aliasing bound. Mode \(k\) is read through
the Fourier weight at index \(2k\), and that bin is at or past the Nyquist
index \(q/2\) once \(4k\ge q\). A basis of \(n\) modes stores labels through
\(n\), so the grid is legal only for \(4n<q\). The coarse action uses \(q/2\)
nodes. The smallest multiple of four satisfying the inequality is
\(q=4n+4\). The rate repeats the solve at \(n+2\) and once more at \(n+4\),
so the stored order has to meet \(4(n+4)+4\). `GoldenOptions::new` stores
that order.
A shorter order is `GoldenRefusal::QuadratureBelowNyquist`. The stored order is never replaced by
the larger of the two. The chirp factor \(\mathrm{d}s/\mathrm{d}\varphi\) is
not band-limited, so this is the Fourier predicate the Hill section already
uses, not an exact integral for every surface.

`SegmentBasis::Lobatto { elements, degree }` replaces the sines by elements with
a hierarchical Lobatto basis. Each surface has one panel of `elements` elements
of polynomial `degree`, and the hop is the common vertex of both panels. On
analytic surfaces the error falls exponentially with the degree, and not with
the cube of the number of modes. The path and its determinant then come from
`nonadiabatic_lobatto`, see `docs/orgmode/nonadiabatic.org`. The quadrature
order above and the sections on the stationary point, the fluctuation
determinants and the mode tail describe the sine bases.

## Stationary point

The unknowns are the hop, the coefficients of both segments, and \(\tau\).
Newton's method uses the analytic gradient and Hessian of \(S\). The Hessian
is indefinite, because \(\tau\) is a maximum of \(S\), so the step is an LU
solve. A trial step is halved, at most sixteen times, and kept only when the
infinity norm of the gradient falls and both segment durations stay finite
and nonzero. There is no projection of \(\tau\) into \((0,\beta\hbar)\).

The solve stops when that norm and the change in \(S\) are both at most
\(\mathrm{tol}\,(1+|S|)\), with \(\mathrm{tol}\) the Hill action tolerance
\(5\times10^{-8}\). Exhausting the iterations, a singular Newton matrix, or a
line search that never decreases the gradient is a typed refusal. A residual
in the hop or in the coefficients is `GoldenRuleRefusal::HoppingPoint`. A
residual in \(\tau\), a duration of zero, or a time curvature that is not
strictly negative is `GoldenRuleRefusal::StationaryTau`.

The on-shell curvature \(\partial^2S/\partial\tau^2\) is the Schur complement
of this Hessian after the hop and the coefficients have been eliminated. On a
harmonic pair it reproduces the second derivative of the on-shell action,
Eq. (65) of the 2015 paper.

## Rate

Equations (50) and (51) of the 2015 paper give the same rate in two
groupings of the prefactor,
\[
kZ_0
=\sqrt{2\pi\hbar}\,\frac{\Delta^2}{\hbar^2}
\sqrt{\frac{C_0 C_1}{-\Sigma}}\,\mathrm{e}^{-S/\hbar}
=\sqrt{2\pi\hbar}\,\frac{\Delta^2}{\hbar^2}
\sqrt{\frac{C_0 C_1}{C}}
\left(-\frac{\partial^2S}{\partial\tau^2}\right)^{-1/2}
\mathrm{e}^{-S/\hbar}.
\]
Here \(\Sigma=C\,\partial^2S/\partial\tau^2\), \(C\) is the determinant of the
second derivatives of \(S\) at the two endpoints, and \(C_n=\det(-\partial^2S_n/\partial x_i\partial x_f)\)
is the van Vleck determinant of segment \(n\). The implementation evaluates
\[
k
=\sqrt{2\pi\hbar}\,\frac{\Delta^2}{\hbar^2}
\sqrt{\frac{C_0 C_1}{-C\,\partial^2S/\partial\tau^2}}
\,\mathrm{e}^{-S/\hbar}\,/\,Z_0.
\]
The square root is taken only when its argument is positive and finite. A
non-positive argument, which is what a wrong-sign fluctuation determinant
produces, is a runtime error rather than an absolute value.

\(\Delta\) in that formula is \(\Delta(x^\ddagger)\), the leading semiclassical
value for a smooth nonzero coupling. The exact position integrand carries
\(\Delta(x')\Delta(x'')\). Steepest descent in the 2015 paper sets
\(x'=x''=x^\ddagger\) and then evaluates the prefactor there. Putting
\(\nabla\log\Delta\) into the exponent moves that saddle by \(O(\hbar)\) and
changes the action by \(O(\hbar^2)\), which is an \(O(\hbar)\) correction of
the exponent and of the relative rate. The same order also contains the
curvature of \(\Delta\) and the higher derivatives of the action. This rate
does not include those terms.

The same leading factor is what the normal-regime and inverted-regime orbits
already use. It is not an intermediate-coupling theory, a nonconvex rate, or
a reoptimized non-Condon instanton. It does not apply when \(\Delta(x^\ddagger)\)
is zero, when the field is singular, at a conical intersection or a branch
point, or when \(\Delta\) changes across the saddle width. A zero, including
a stored constant zero and a field that returns zero at the hop, is
`GoldenRefusal::VanishingCoupling`, not a rate of zero. A negative finite
value is squared. The mode-tail bar was derived for a constant coupling. With
a field it remains that certificate only when \(\Delta\) is smooth across the
hop displacement of the mode ladder. A steep field turns that displacement
into a coupling error the bar does not bound.

On a harmonic surface the van Vleck blocks cancel the reactant partition
function, \(C_0 C_1/C=Z_0^2\), and the rate collapses to
\[
k=\frac{\Delta^2}{\hbar^2}
\sqrt{\frac{2\pi\hbar}{-\partial^2S/\partial\tau^2}}
\,\mathrm{e}^{-S/\hbar}.
\]
At \(\hbar=1\) the prefactor \(\Delta^2/\hbar^2\) is \(\Delta^2/\hbar\), which
is the abbreviated form of that harmonic reduction. The \(\hbar=0.7\)
comparison keeps the \(\hbar^2\) in the denominator.

\(Z_0=\mathrm{e}^{-\beta V_{\min}}\mathrm{e}^{\Lambda}\), where \(\Lambda\) is
`hill_log_ratio` on the constant mass-weighted Hessian at the reactant
minimum, with no zero mode removed. For a harmonic well of frequency
\(\omega\) and \(V_{\min}=0\), \(\mathrm{e}^{\Lambda}=1/(2\sinh(\beta\hbar\omega/2))\).
The minimum is `canonical_minimum`. A gradient above the tolerance, or a
non-positive curvature, is the existing reactant refusal.

## Fluctuation determinants

\(C_n\) comes from the open-segment Jacobi monodromy, propagated with the same
Störmer rule as the periodic sector determinant. The Störmer expansion
converges for \(\omega h<2\). The coarse grid takes half that radius,
\(\omega h\le 1\), which is \(\varphi=\omega|\tau|\) panels. On a constant
curvature the position block is \(B=h\sinh(n\gamma)/\sinh\gamma\), with
\(\cosh\gamma=1+(\omega h)^2/2\) and \(nh=|\tau|\). Expanding \(\gamma\) gives
\[
\Delta\ln|B|
=(\omega h)^2\left(\frac{\varphi\coth\varphi}{24}+\frac18\right)+O((\omega h)^4).
\]
The leading term is at most the tolerance once the count also includes
\(\varphi\sqrt{(\varphi\coth\varphi/24+1/8)/\mathrm{tol}}\). The panel count
is the sum of those two requirements, rounded up. A phase of zero does not
request a panel and is `GoldenRefusal::MissingPanel`. There is no constant minimum and
no cap on the Neville depth. Later levels use \(2,3,\ldots\) times that
count and stop when half the gap of \(\ln|\det B|\) is within the action
tolerance. A gap that stops falling is a runtime refusal. A panel count that
overflows before that is `SiError::Coarse`. In mass-weighted
coordinates \(q=M^{1/2}x\),
\[
\frac{\partial^2S_n}{\partial x_i\partial x_i}=M^{1/2}B^{-1}A\,M^{1/2},\quad
\frac{\partial^2S_n}{\partial x_i\partial x_f}=-M^{1/2}B^{-1}M^{1/2},\quad
\frac{\partial^2S_n}{\partial x_f\partial x_f}=M^{1/2}DB^{-1}M^{1/2},
\]
and \(C_n=\det(- \partial^2S_n/\partial x_i\partial x_f)\), signs included.
The endpoint matrix, ordered as (reactant end, product end), is
\[
\begin{pmatrix}
\partial_{ii}S_0+\partial_{ff}S_1 & \partial_{if}S_0+(\partial_{if}S_1)^{\mathsf T}\\
(\partial_{if}S_0)^{\mathsf T}+\partial_{if}S_1 & \partial_{ff}S_0+\partial_{ii}S_1
\end{pmatrix}.
\]
Both triangles are filled before the matrix is symmetrised. \(C\) is its
determinant. The periodic Hill determinant is not used for \(C_n\): the
segment is an open bounce with a velocity cusp at the hop, so the periodic
boundary condition is the wrong one. Hill determinants of the two segments
are computed and enter the error bar only.

## Inverted regime

When the slopes at the crossing have the same sign, the stationary product
time is negative and the reactant time exceeds \(\beta\hbar\). The quadrature,
the monodromy and the van Vleck determinants keep that signed duration. The
rate formula is unchanged. A square-root argument that is not positive is
refused.

## Error bar

Every returned rate carries an absolute bar. \(\delta\ln k\) is the sum of
seven nonnegative terms, and the bar is \(|k|\,\delta\ln k\) plus the
algebraic remainder of the returned rate.

1. Action: \(|S_{\mathrm{fine}}-S_{\mathrm{coarse}}|/\hbar\). The coarse
   integral uses half the Gauss–Legendre nodes.
2. Curvature: half the relative change of \(\partial^2S/\partial\tau^2\).
   The square root in the prefactor contributes that one half.
3. Monodromy: \(\mathrm{bar}_0+\mathrm{bar}_1\). Each segment bar is half
   the last Neville gap of \(\ln|\det B|\). \(C_n\) and the endpoint
   determinant both move with those blocks, so the two half-gaps are added
   twice.
4. Reactant Hill: the mode-4 versus mode-6 gap of `hill_log_ratio` on the
   reactant well.
5. Reactant-segment Hill: the same gap on the open reactant segment. It is
   a witness. It is not \(C_0\).
6. Product-segment Hill: the same gap on the product segment.
7. Newton: \(|g\cdot H^{-1}g|/\hbar\), the quadratic action left by the last
   accepted step.

The mode term is not part of \(\delta\ln k\). A step is the difference of two
absolute rate estimates, so its noise is \(\mathrm{noise}_n+\mathrm{noise}_{n+2}\),
rounded outward. A step no larger than that sum is not a measured tail: the
returned number is the \(n+2\) sample, and the mode term is
\(\mathrm{amplify}(n+2)\,(\mathrm{step}+\mathrm{noise}_n+\mathrm{noise}_{n+2})\,(1+\mathrm{ratio})\).
\(\mathrm{ratio}\) is the largest relative extrapolation error of
\(n^{-3}(1+\beta/n)\) on \(|\beta|\le 3/2\), and the product is an outward
interval. A resolved step returns the cubic extrapolation
\(k(n+2)-(k(n)-k(n+2))\,a\) with \(a=1/((1+2/n)^3-1)\). The rounding
radius is the distance from that returned product to the enclosure of the
same product. The windows at \(n\), \(n+2\) and \(n+4\) have to shrink at
least as fast as \(n^{-3}(1-\tfrac{3}{2n})\) and agree within the cubic
remainder; otherwise the call is `GoldenRefusal::ModeTail` or
`GoldenRefusal::TailUnverified`. The returned mode term is the hidden-step
bound plus the distance to the \(n^{-1}\) pole, not the cubic remainder.
The bound is not an Euler–Maclaurin estimate of an arbitrary function of
\(n\). A power slower than the band is refused, not covered by a larger
multiple of the same remainder. A failed finer solve is an error, not a
dropped term.

`golden_rule_rate_single_rung` has one number of modes and no tail to certify.
Its mode term is an estimate. The surfaces are expanded about the path from their
values at the quadrature nodes, and the path is solved again on Lobatto elements
of a high degree. A change \(\epsilon\) of \(\ln k\) gives the term
\(|k|(\mathrm{e}^{\epsilon}-1)\). This takes no evaluation of a surface. Too few
modes for such an estimate are `GoldenRefusal::CoarsePath`.

With `SegmentBasis::Lobatto` the pair is solved at `degree` and at `degree + 2`,
and the higher degree is returned. The bar is the sum of the differences between
the two solves in the action, the curvature, the fluctuation factor, the reactant
partition function and the determinants of the panels, the residual of the Newton
iteration, a bound of the rounding error of the fluctuation factor and of the
partition function, and the relative change of the rate. A bar as large as the rate
is `Gamma2Refusal::InsufficientRefinement`.

No diabatic many-atom surface is shipped with a seed and a referee.
`certified_many_atom_diabatic` is `GoldenRefusal::ManyAtomUncertified`.
`DiabaticPair::from_rgpot` still pairs two evaluators the caller supplies.

The hopping residual
\(\max(\|g_{\mathrm{hop}}\|_\infty,\|g_{\mathrm{coeff}}\|_\infty)\)
classifies a refusal as a hopping point. It does not enter the bar.
