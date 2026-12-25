`determinant = "interpolated"` takes whole Hessians from an rgpot engine that
reports an exact Hessian-vector product, at the points of the interpolation and
at the nodes of the orbit in every Newton step that asks the surface. An engine that
keeps the Hessian of its last geometry, such as that of NWChem, calculates one
Hessian for each of them in place of the products that a step asks for. The
report counts them in `evaluations.hessians`, apart from the force calls and
the products, and in the new CSV column `hessians`. In the library, `Pes::whole_hessian` offers a surface's own
Hessian.
