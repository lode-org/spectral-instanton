//! Overflow-safe exponential of a symmetric 2x2 potential matrix.

use super::GeneralizedNaModel;

#[inline]
fn sinhc(z: f64) -> f64 {
    if z.abs() < 1e-4 {
        let z2 = z * z;
        1.0 + z2 / 6.0 + z2 * z2 / 120.0 + z2 * z2 * z2 / 5040.0
    } else {
        z.sinh() / z
    }
}

pub(super) struct MatExp2x2Jet {
    pub(super) scale: f64,
    pub(super) m: [[f64; 2]; 2],
    pub(super) dm: [[f64; 2]; 2],
    pub(super) d2m: [[f64; 2]; 2],
}

/// Overflow-safe `exp(-alpha * V(x)) = exp(scale) * M` and exact 1st and 2nd
/// Frechet derivatives wrt `x` for the 2x2 symmetric diabatic potential matrix
/// `V(x) = [[V_0(x), delta], [delta, V_1(x)]]`.
pub(super) fn mat_exp_2x2_jet(
    model: &dyn GeneralizedNaModel,
    alpha: f64,
    x: f64,
    delta: f64,
) -> MatExp2x2Jet {
    let (v0, dv0, d2v0) = model.v0_jet(x);
    let (v1, dv1, d2v1) = model.v1_jet(x);
    let vbar = 0.5 * (v0 + v1);
    let dv = 0.5 * (v0 - v1);
    let r = dv.hypot(delta);

    let (c, s) = if r < 1e-15 {
        (1.0, 0.0)
    } else if dv >= 0.0 {
        let a = delta;
        let b = -(dv + r);
        let nrm = a.hypot(b);
        (a / nrm, b / nrm)
    } else {
        let a = r - dv;
        let b = -delta;
        let nrm = a.hypot(b);
        (a / nrm, b / nrm)
    };

    let scale = -alpha * (vbar - r);
    let z = 2.0 * alpha * r;
    let e1 = (-z).exp();

    let f00 = -alpha;
    let f11 = -alpha * e1;
    let f01 = -alpha * (-alpha * r).exp() * sinhc(alpha * r);
    let f000 = 0.5 * alpha * alpha;
    let f111 = 0.5 * alpha * alpha * e1;
    let (f001, f011) = if z < 1e-4 {
        let z2 = z * z;
        let z3 = z2 * z;
        (
            alpha * alpha * (0.5 - z / 6.0 + z2 / 24.0 - z3 / 120.0),
            alpha * alpha * (0.5 - z / 3.0 + z2 / 8.0 - z3 / 30.0),
        )
    } else {
        ((f01 - f00) / (2.0 * r), (f11 - f01) / (2.0 * r))
    };

    let c2 = c * c;
    let s2 = s * s;
    let cs = c * s;

    let b00 = c2 * dv0 + s2 * dv1;
    let b11 = s2 * dv0 + c2 * dv1;
    let b01 = cs * (dv1 - dv0);
    let c00 = c2 * d2v0 + s2 * d2v1;
    let c11 = s2 * d2v0 + c2 * d2v1;
    let c01 = cs * (d2v1 - d2v0);

    let d00 = f00 * b00;
    let d11 = f11 * b11;
    let d01 = f01 * b01;
    let dd00 = f00 * c00 + 2.0 * (f000 * b00 * b00 + f001 * b01 * b01);
    let dd11 = f11 * c11 + 2.0 * (f011 * b01 * b01 + f111 * b11 * b11);
    let dd01 = f01 * c01 + 2.0 * (f001 * b00 * b01 + f011 * b01 * b11);

    let back = |a00: f64, a01: f64, a11: f64| -> [[f64; 2]; 2] {
        let off = cs * (a00 - a11) + (c2 - s2) * a01;
        [
            [c2 * a00 - 2.0 * cs * a01 + s2 * a11, off],
            [off, s2 * a00 + 2.0 * cs * a01 + c2 * a11],
        ]
    };

    MatExp2x2Jet {
        scale,
        m: back(1.0, 0.0, e1),
        dm: back(d00, d01, d11),
        d2m: back(dd00, dd01, dd11),
    }
}
