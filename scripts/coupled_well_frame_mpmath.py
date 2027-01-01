"""mpmath reference value for one time grid of the sector determinant.

Four Stormer steps over half a period of the CoupledWell with ``v0 = 1``, a
rotated basis and a given two-term orbit: the case ``rotated_proton_frame`` of
``lobatto_cert.rs``. The Hessian is evaluated exactly at every step instead of
through a Chebyshev interpolant, and the frames are made orthonormal once at
the matching point. All given numbers are the binary64 values of the test.
"""

from __future__ import annotations

import math

from mpmath import matrix, mp, mpf

mp.dps = 60

MASS = 1822.8885 * 1.00782503
ANGLE = 2.0 * math.pi / 180.0
# Row atom, column direction of the basis, each entry rounded to binary64.
WEIGHT = matrix(2)
WEIGHT[0, 0] = WEIGHT[1, 1] = mpf(math.cos(ANGLE) / math.sqrt(MASS))
WEIGHT[0, 1] = mpf(-math.sin(ANGLE) / math.sqrt(MASS))
WEIGHT[1, 0] = mpf(math.sin(ANGLE) / math.sqrt(MASS))

HALF = mpf(2.4) / 2
PANELS, ANCHOR = 4, 1
PHASE = math.pi * 0.4 / 1.2
MODE = matrix([mpf(math.sin(PHASE)), 0])
MODE_RATE = matrix([mpf((math.pi / 1.2) * math.cos(PHASE)), 0])
NORM = mpf(0.8)
# Constant and first cosine of x and y; chirp centre 1 and width 3.
X_ORBIT = (mpf(0.15), mpf(0.04))
Y_ORBIT = (mpf(0.02), mpf(-0.03))


def curvature(tau):
    centre = mp.cos(1)
    ends = [mp.asinh((edge - centre) / 3) for edge in (1, -1)]
    here = mp.asinh((mp.cos(mp.pi * tau / HALF) - centre) / 3)
    cosine = (2 * here - ends[0] - ends[1]) / (ends[0] - ends[1])
    x = X_ORBIT[0] + X_ORBIT[1] * cosine
    y = Y_ORBIT[0] + Y_ORBIT[1] * cosine
    spring = mpf(8) / 25
    slope = -2 * x / 5
    hessian = matrix(2)
    hessian[0, 0] = mpf(4) / 25 * (3 * x * x / 25 - 1)
    hessian[0, 0] += spring * (slope**2 - 2 * (y - x * x / 5) / 5)
    hessian[0, 1] = hessian[1, 0] = spring * slope
    hessian[1, 1] = spring
    return WEIGHT.T * hessian * WEIGHT


def leg(start, h, steps, value, rate, dirichlet):
    """Orthonormal frame at the matching point and the logarithm of its volume."""
    before, now = value, value + h * rate
    if not dirichlet:
        now += h * h / 2 * (curvature(start) * value)
    for index in range(1, steps + 1):
        after = 2 * now - before + h * h * (curvature(start + index * h) * now)
        if index < steps:
            before, now = now, after
    rate = (after - before) / (2 * h)
    gram = now.T * now + rate.T * rate
    inverse = (mp.cholesky(gram).T) ** -1
    return now * inverse, rate * inverse, mp.log(mp.det(gram)) / 2


def legs(dirichlet):
    one, none = mp.eye(2), mp.zeros(2)
    h = HALF / PANELS
    values = (none, one, none, -one) if dirichlet else (one, none, one, none)
    y_left, p_left, left = leg(mpf(0), h, ANCHOR, *values[:2], dirichlet)
    y_right, p_right, right = leg(HALF, -h, PANELS - ANCHOR, *values[2:], dirichlet)
    wronskian = y_left.T * p_right - p_left.T * y_right
    modes = [y.T * MODE + p.T * MODE_RATE for y, p in ((y_left, p_left), (y_right, p_right))]
    return wronskian, modes, left + right


def log_det():
    wronskian, (left, right), volume = legs(True)
    bordered = mp.zeros(3)
    for i in range(2):
        bordered[i, 2], bordered[2, i] = left[i], right[i]
        for j in range(2):
            bordered[i, j] = wronskian[i, j]
    unit_left, unit_right = left / mp.norm(left), right / mp.norm(right)
    # The grid's error along the zero mode, also taken out of the even sector.
    shift = (unit_left.T * wronskian * unit_right)[0]
    gram = (MODE.T * MODE)[0] + (MODE_RATE.T * MODE_RATE)[0]
    total = volume + mp.log(abs(mp.det(bordered))) + mp.log(NORM) - mp.log(gram)
    total -= mp.log(mp.norm(left)) + mp.log(mp.norm(right))
    wronskian, (left, right), volume = legs(False)
    unit_left, unit_right = left / mp.norm(left), right / mp.norm(right)
    wronskian -= shift * (unit_left * unit_right.T)
    total += volume + mp.log(abs(mp.det(wronskian)))
    return -(2 * mp.log(4) + total) / 2


if __name__ == "__main__":
    print(mp.nstr(log_det(), 34))
