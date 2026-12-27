! First-order forward mode along several directions at once.
!
! A value carries the function and its derivative along each of `width`
! directions. The derivatives use the expressions of d1 in dual_mod, so a
! direction has the bits of d1 there. All directions share the values, the
! divisions and the calls of the mathematical library. `width` is the number of
! coordinates of the molecule: one evaluation gives a whole Hessian.
module tangent_mod
  use iso_c_binding, only: c_int64_t, c_double
  implicit none
  integer, parameter :: width = 18
  integer(c_int64_t), save :: tangent_ops = 0_c_int64_t
  type :: tangent
    sequence
    real(c_double) :: re
    real(c_double) :: d(width)
  end type
  interface operator(*)
    module procedure mul_dd, mul_dr, mul_rd, mul_d4, mul_4d
  end interface
  interface operator(/)
    module procedure div_dd, div_dr, div_rd, div_d4, div_4d
  end interface
  interface operator(+)
    module procedure add_dd, add_dr, add_rd, add_d4, add_4d
  end interface
  interface operator(-)
    module procedure sub_dd, sub_dr, sub_rd, sub_d4, sub_4d, neg_d
  end interface
  interface operator(**)
    module procedure pow_di
  end interface
  interface assignment(=)
    module procedure assign_real, assign_int
  end interface
  interface real
    module procedure tangent_real
  end interface
  interface sqrt
    module procedure tangent_sqrt
  end interface
  interface exp
    module procedure tangent_exp
  end interface
  interface abs
    module procedure tangent_abs
  end interface
  interface cos
    module procedure tangent_cos
  end interface
  interface sin
    module procedure tangent_sin
  end interface
  interface tan
    module procedure tangent_tan
  end interface
  interface tanh
    module procedure tangent_tanh
  end interface
  interface cosh
    module procedure tangent_cosh
  end interface
  interface acos
    module procedure tangent_acos
  end interface
  interface atan
    module procedure tangent_atan
  end interface
  interface max
    module procedure tangent_max
  end interface
contains
  impure elemental subroutine tally()
    tangent_ops = tangent_ops + 1_c_int64_t
  end subroutine

  impure elemental function add_dd(a, b) result(c)
    type(tangent), intent(in) :: a, b
    type(tangent) :: c
    call tally()
    c%re = a%re + b%re
    c%d = a%d + b%d
  end function

  impure elemental function add_dr(a, b) result(c)
    type(tangent), intent(in) :: a
    real(c_double), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a%re + b
    c%d = a%d
  end function

  impure elemental function add_rd(a, b) result(c)
    real(c_double), intent(in) :: a
    type(tangent), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a + b%re
    c%d = b%d
  end function

  impure elemental function add_d4(a, b) result(c)
    type(tangent), intent(in) :: a
    real, intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a%re + b
    c%d = a%d
  end function

  impure elemental function add_4d(a, b) result(c)
    real, intent(in) :: a
    type(tangent), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a + b%re
    c%d = b%d
  end function

  impure elemental function sub_dd(a, b) result(c)
    type(tangent), intent(in) :: a, b
    type(tangent) :: c
    call tally()
    c%re = a%re - b%re
    c%d = a%d - b%d
  end function

  impure elemental function sub_dr(a, b) result(c)
    type(tangent), intent(in) :: a
    real(c_double), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a%re - b
    c%d = a%d
  end function

  impure elemental function sub_rd(a, b) result(c)
    real(c_double), intent(in) :: a
    type(tangent), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a - b%re
    c%d = -b%d
  end function

  impure elemental function sub_d4(a, b) result(c)
    type(tangent), intent(in) :: a
    real, intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a%re - b
    c%d = a%d
  end function

  impure elemental function sub_4d(a, b) result(c)
    real, intent(in) :: a
    type(tangent), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a - b%re
    c%d = -b%d
  end function

  impure elemental function neg_d(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    call tally()
    c%re = -a%re
    c%d = -a%d
  end function

  impure elemental function mul_dd(a, b) result(c)
    type(tangent), intent(in) :: a, b
    type(tangent) :: c
    call tally()
    c%re = a%re * b%re
    c%d = a%re * b%d + a%d * b%re
  end function

  impure elemental function mul_dr(a, b) result(c)
    type(tangent), intent(in) :: a
    real(c_double), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a%re * b
    c%d = a%d * b
  end function

  impure elemental function mul_rd(a, b) result(c)
    real(c_double), intent(in) :: a
    type(tangent), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a * b%re
    c%d = a * b%d
  end function

  impure elemental function mul_d4(a, b) result(c)
    type(tangent), intent(in) :: a
    real, intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a%re * b
    c%d = a%d * b
  end function

  impure elemental function mul_4d(a, b) result(c)
    real, intent(in) :: a
    type(tangent), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a * b%re
    c%d = a * b%d
  end function

  impure elemental function div_dd(a, b) result(c)
    type(tangent), intent(in) :: a, b
    type(tangent) :: c
    call tally()
    c%re = a%re / b%re
    c%d = (a%d * b%re - a%re * b%d) / (b%re * b%re)
  end function

  impure elemental function div_dr(a, b) result(c)
    type(tangent), intent(in) :: a
    real(c_double), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a%re / b
    c%d = a%d / b
  end function

  impure elemental function div_rd(a, b) result(c)
    real(c_double), intent(in) :: a
    type(tangent), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a / b%re
    c%d = -a * b%d / (b%re * b%re)
  end function

  impure elemental function div_d4(a, b) result(c)
    type(tangent), intent(in) :: a
    real, intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a%re / b
    c%d = a%d / b
  end function

  impure elemental function div_4d(a, b) result(c)
    real, intent(in) :: a
    type(tangent), intent(in) :: b
    type(tangent) :: c
    call tally()
    c%re = a / b%re
    c%d = -a * b%d / (b%re * b%re)
  end function

  impure elemental function pow_di(a, n) result(c)
    type(tangent), intent(in) :: a
    integer, intent(in) :: n
    type(tangent) :: c
    real(c_double) :: base
    if (n == 0) then
      c%re = 1d0
      c%d = 0d0
      return
    end if
    if (n == 1) then
      c = a
      return
    end if
    if (n == 2) then
      c = a * a
      return
    end if
    call tally()
    base = a%re ** (n - 1)
    c%re = a%re * base
    c%d = real(n, c_double) * base * a%d
  end function

  impure elemental subroutine assign_real(a, b)
    type(tangent), intent(out) :: a
    real(c_double), intent(in) :: b
    call tally()
    a%re = b
    a%d = 0d0
  end subroutine

  impure elemental subroutine assign_int(a, b)
    type(tangent), intent(out) :: a
    integer, intent(in) :: b
    call tally()
    a%re = real(b, c_double)
    a%d = 0d0
  end subroutine

  impure elemental function tangent_real(a) result(c)
    type(tangent), intent(in) :: a
    real(c_double) :: c
    c = a%re
  end function

  impure elemental function tangent_sqrt(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    call tally()
    c%re = sqrt(a%re)
    c%d = a%d / (2d0 * c%re)
  end function

  impure elemental function tangent_exp(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    call tally()
    c%re = exp(a%re)
    c%d = c%re * a%d
  end function

  impure elemental function tangent_abs(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    real(c_double) :: s
    call tally()
    s = sign(1d0, a%re)
    c%re = abs(a%re)
    c%d = s * a%d
  end function

  impure elemental function tangent_sin(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    real(c_double) :: co
    call tally()
    co = cos(a%re)
    c%re = sin(a%re)
    c%d = co * a%d
  end function

  impure elemental function tangent_cos(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    real(c_double) :: s
    call tally()
    s = sin(a%re)
    c%re = cos(a%re)
    c%d = -s * a%d
  end function

  impure elemental function tangent_tan(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    real(c_double) :: co
    call tally()
    co = cos(a%re)
    c%re = tan(a%re)
    c%d = a%d / (co * co)
  end function

  impure elemental function tangent_tanh(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    call tally()
    c%re = tanh(a%re)
    c%d = (1d0 - c%re * c%re) * a%d
  end function

  impure elemental function tangent_cosh(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    real(c_double) :: sh
    call tally()
    sh = sinh(a%re)
    c%re = cosh(a%re)
    c%d = sh * a%d
  end function

  impure elemental function tangent_acos(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    call tally()
    c%re = acos(a%re)
    c%d = -a%d / sqrt(1d0 - a%re * a%re)
  end function

  impure elemental function tangent_atan(a) result(c)
    type(tangent), intent(in) :: a
    type(tangent) :: c
    call tally()
    c%re = atan(a%re)
    c%d = a%d / (1d0 + a%re * a%re)
  end function

  impure elemental function tangent_max(a, b) result(c)
    type(tangent), intent(in) :: a, b
    type(tangent) :: c
    call tally()
    if (a%re >= b%re) then
      c = a
    else
      c = b
    end if
  end function
end module
