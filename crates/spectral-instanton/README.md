# spectral-instanton

Rust port of the cosine instanton. The hot path does not call Python.
v1 is serial: one core, and a threaded BLAS pinned to one thread, so a paper
wall stays a serial wall. `Pes::evaluate` is the batch a device surface can
own later (rsx, or CPMD through rgpot). The cosine Jacobian is the dense
contraction in `galerkin`.

Build with a system LAPACK and BLAS (`liblapack-dev` on Debian). The
[installation page](../../docs/orgmode/install.org) lists every prerequisite and
the cargo features.

```
cargo test --release --test parity
```

The H + CH4 parity test is ignored unless the crate is built with
`--features cbe-surface` (which needs `python3` and `gfortran`).

For the configuration-driven `spectral-instanton rate|orbit|scan` CLI,
JSON/CSV schemas, rgpot/gpridge setup, and Python bindings, see
[QUICKSTART.md](QUICKSTART.md).

## Calling it

`Pes::evaluate` is Python `pes(xs, deriv)`.

- `xs` is row-major `(n_geom, n_dof)`
- `deriv` is 0, 1, or 2
- the gradient is dV, not the force
- the Hessian is `(n_geom, n_dof, n_dof)`

```rust
use spectral_instanton::{
    action_tolerance, find_instanton, hill_log_ratio, CallCounter, ExternalMotion, Pes,
};

fn orbit<P: Pes>(
    pes: &mut P,
    x_ts: &[f64],
    e_ts: f64,
    rayleigh: f64,
    mode: &[f64],
    masses: &[f64],
    beta: f64,
) {
    let mut counter = CallCounter::default();
    let inst = find_instanton(
        x_ts,
        e_ts,
        rayleigh,
        mode,
        masses,
        ExternalMotion::None,
        beta,
        pes,
        &mut counter,
        action_tolerance(),
    )
    .unwrap();
    let _kept = (inst.coeff, hill_log_ratio);
}
```

`DoubleWell` is the quartic `V0 (x^2/x0^2 - 1)^2`. `spectral_splitting`
scores the kink the way `run_doublewell.py` of the reproducibility package does.

`CbePes::open` loads `cbe_eval` from the i-PI 3.3.1 CH4+H library.
`spectral_kappa` is the analytic-gradient path of `bench_cbe_fast.py` in the reproducibility package.
The Fortran common block is not re-entrant.

## Bordered Hill tail and Ward Hessian completion

The bordered Hill routes eliminate the high Fourier modes in a band and factor
the lowest modes with the zero-mode border as a dense matrix. The widths follow
from the tolerance: the effect of the dropped couplings on `ln|det|` is bounded
by a tenth of it, and the bound is part of `HillRatio::third_order`.
`HillRatio::sectors` reports the work.

A border that holds rigid motions beside the phase mode (`n_remove` above one)
states that the surface is invariant under total translations.
`hill_log_ratio_bordered` then strips the three kinetic-only translation
channels from the exterior Fourier harmonics with an atom-space Householder
reflector and leaves the finite bordered determinant and the free normalization
unchanged. The mean curvature of a translation is rounding noise of either
sign, and priced like a vibration it puts an infinite charge on every omitted
harmonic. Pass the border of the phase mode alone when atoms are pinned or an
external field acts; `hill_log_ratio_bordered_translation_tail` is the same
ratio and refuses that border.
`hill_bordered_core_perturbation_bound` returns a `SignedCorePerturbationBound`
certifying the signed first-variation shift of the finite projected bordered
core between two sampled mass-weighted Hessian orbits (refusing when the
weighted Frobenius norm reaches one or inertia changes).

For off-stationary Hessian construction from gradients, `ward_rigid_basis`
builds the mass-weighted rigid/internal SVD decomposition and exact Ward
rigid-column images (`WardRigidBasis`), `ward_complete_from_internal_hvps`
assembles the full symmetric Cartesian and mass-weighted Hessians
(`WardHessian`) from the `d - r` internal directional products, and
`ward_hessian_from_pes` batches those internal displacements against a `Pes`
using `FiniteDiffStencil::{Central, FivePointD5, SevenPointD7}`. See
[the method page](../../docs/orgmode/method.org) and
[limitations](../../docs/orgmode/limitations.org) for the identities and
invariance requirements.

## Cold checkpoint

`write_cold_ladder_checkpoint` replaces one SICD file with the finite rates
of a ladder prefix. `read_cold_ladder_checkpoint` returns those rates and
refuses a bad checksum, a different model digest, or a different system.

`cold_ladder_checkpoint` writes an SICD file after every station, including
a station that came back as an error. `cold_ladder_resume` returns those
stored rows and solves the rest, then replaces the file again. The format,
the version checksum, and the refusal rules are in
`docs/measurements/cold-checkpoint.md`.

## Stack

`find_instanton` is the host. `newton_cc` solves the bordered cosine equations
with the chord Newton of `rgmin::chord` and keeps a kinetic floor of one
quarter; `rgmin::continuation` carries the orbit over the period. The scalar
minimizers of `rgmin` do not apply, since the Jacobian has index one.
`OrbitOptions` holds the choices of both loops, for `solve_orbit_with` and
`uniform_ln_kappa_refined_with`.
`cartesian_lbfgs_steps` is L-BFGS on Cartesian coordinates, off that wall.

Periodic pairs are `linkcell::pairs_within`, then `Cell::dist2_shifted`
on the image the row already carries. A bare difference is
`Cell::displacement_euclidean`, the nearest image also in a skewed cell.
`RgpotForcePes` turns an rgpot force into deriv 0 and 1 by storing minus
the force. deriv 2 is an analytic Hessian, the CBE difference, or
`rgsaddle::sparse_hessian`. `PesBand` implements `BandSurface::eval`
and does not climb or follow a minimum mode.

The domain cut is the Hilbert running count from seams-core
`0fc9ec493afa2ad9ea9f9307160c15674f964cf5`. This crate does not open an
MPI communicator.

`Cargo.toml` asks for the same release lines of `linkcell` and `minimage` as
`rgmin`, `rgsaddle` and `rginstanton` do. A program that links them has one copy
of each crate and of each C interface. Those three crates ask for
`rgsafemath-core` 0.12 and this one for 0.14.1, so a build holds both. They have no
C interface that could clash.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
