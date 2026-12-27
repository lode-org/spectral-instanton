! Products of the Hessian of the CBE surface with several directions at each
! geometry. The directions go through the gradient in blocks of `width`, which
! share one evaluation of the potential. `ops` and `scale(k)` are what `cbe_hvp`
! returns for direction k alone.
subroutine cbe_products_init() bind(c, name="cbe_products_init")
  implicit none
  call wprepot()
end subroutine

subroutine cbe_products(n, m, x, v, hv, ops, scale) bind(c, name="cbe_products")
  use iso_c_binding
  use tangent_mod
  implicit none
  integer(c_int), value :: n, m
  real(c_double), intent(in) :: x(18, n), v(18, n, m)
  real(c_double), intent(out) :: hv(18, n, m)
  integer(c_int64_t), intent(out) :: ops
  real(c_double), intent(out) :: scale(m)
  integer, parameter :: natom = 25, isurf = 5, jsurf = 15
  type(tangent) :: pengygs, pengyes(isurf), pengyij(jsurf)
  type(tangent) :: dgscart(natom, 3), descart(natom, 3, isurf), dijcart(natom, 3, jsurf)
  common /wusrocm/ pengygs, pengyes, pengyij, dgscart, descart, dijcart
  type(tangent) :: cart(6, 3), en
  integer :: j, a, c, k, first, lane, lanes, along
  scale = 0d0
  ops = 0_c_int64_t
  do j = 1, n
    do first = 1, m, width
      lanes = min(width, m - first + 1)
      do a = 1, 6
        do c = 1, 3
          k = (a - 1) * 3 + c
          cart(a, c)%re = x(k, j)
          cart(a, c)%d = 0d0
          cart(a, c)%d(1:lanes) = v(k, j, first:first + lanes - 1)
        end do
      end do
      tangent_ops = 0_c_int64_t
      call wch4hpot_inter(cart, en)
      if (first == 1) ops = ops + tangent_ops
      do a = 1, 6
        do c = 1, 3
          k = (a - 1) * 3 + c
          do lane = 1, lanes
            along = first + lane - 1
            hv(k, j, along) = dgscart(a, c)%d(lane)
            scale(along) = max(scale(along), abs(hv(k, j, along)), abs(dgscart(a, c)%re))
          end do
        end do
      end do
    end do
  end do
end subroutine
