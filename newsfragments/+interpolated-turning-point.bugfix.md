The interpolated determinant refused some rates with `curvature_unresolved`
where the direct one gave them. The determinant can move the orbit a little, and
the orbit then turns past the end of the path on which the Hessians were
measured. The Hessian stayed constant there, which looks like a jump of its
slope and does not go away with more points. The interpolation now goes on past
the end, as far as errors of the Hessians grow there by less than a factor of
four. An orbit that turns farther out is refused with that reason.
