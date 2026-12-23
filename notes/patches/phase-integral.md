# Missing primitives for a next-order phase integral

The pinned stack does not export the scalar operations this reduction needs.
This note is the request to the libraries that own them. Nothing here is a
local substitute, and the instanton code does not vendor one.

## rgmin

`minimize_method` and the one-shot drivers return `Ok` when `maxiter` is
spent even if `grad_norm` is still above `gtol`, unless
`Control::with_require_convergence` asks for `Error::NotConverged`. The
session behind `climb::relax_minimum` keeps that default, so
`relax_reactant` checks
`report.grad_norm <= rgmin::Control::default().gtol` after it and returns
`StationError::NotConverged` when the gradient is still above the
tolerance. Callers reach a minimum through
`rgmin`'s session, `climb::relax_minimum`. A function-value line search
cannot be asked for an `O(ε)` gradient.

There is no public scalar root and no public Gauss–Legendre rule. Brent lives
inside `LineSearch` and is not a standalone bracket.

## rgsaddle

`index_at` already accepts a coordinate of any length. The check that
rejected a length not divisible by three lived in this crate's
`surface::PesPoint::eval`, which duplicates nothing in `rgsaddle` and is
the surface `index_at` reads. That check is gone: a generalized coordinate
is a point. Pair-block Hessians in `hessian_on_pairs` remain Cartesian
triples, because a pair block is three by three.

The band Hermite remesh is not a scalar barrier interpolant, and the
bisection inside RFO is not a public root.

## rgpot

`Pes::evaluate` and `Pes::directional` are real. `Pes::taylor_jet` returns
an interval jet along a real direction and defaults to `TaylorRefusal::NoJet`.
A contour integral of `W2` needs the potential on a complex Bernstein
ellipse, together with an enclosure of `|V|` on that ellipse. With a known
ellipse parameter `ρ > 1` and a bound `|V| ≤ M`, the Chebyshev tail after
degree `n` is at most `2 M ρ^{-n} / (ρ - 1)` (Trefethen, *Approximation
Theory and Approximation Practice*, chapter 8, ISBN 9781611972399). A
finite real sample does not prove `ρ` or `M`. The surface should evaluate
the potential on that ellipse and return the enclosure. A cosine interpolant
of real orbit samples is not that evaluation.

## What this crate does

Real integrals go through `galerkin::cc_grid`, which is a uniform-angle
trapezoidal grid. The symmetric Eckart barrier and the Gaussian benchmark
`V(q) = V0 exp(-q²)` are evaluated from their own closed forms off the
real axis, because those functions are the benchmarks and not a fit of a
molecular surface. The contour is the confocal ellipse at half the elliptic
distance to the nearest pole or complex turning point, so a vanishing
curvature does not set the semi-axes. The Rust integrator uses a fixed
periodic trapezoidal grid. It maps every turning point and pole back to the
complex angle plane, places the boundary halfway to the nearest preimage,
and applies the analytic-strip trapezoidal remainder
`4π M/(exp(Nρ)-1)`. The boundary supremum `M`, denominator clearance, and
floating-point formation error are independent components and add.

`Entrance` is an explicit argument. It is not read from
`ColdSystem::molecule`. A bimolecular entrance is refused before
`climb::relax_minimum`. A unimolecular entrance is that relaxation, then
the mass-weighted Hessian. The zero-point is `½ Σ √λ` over every mode
above the rigid kernel. An unbound vibrational mode is a dissociative
refusal. When the classical orbit energy lies below that full zero-point,
the one-dimensional continuum threshold is refused: the zero-point is
already in the fluctuation determinant, and the orbit energy falls toward
the well bottom as the period grows. When the orbit is above that
zero-point, the molecular next-order term is still refused. There is no
certified complex continuation of the surface.
