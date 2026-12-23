//! Products of 2x2 matrices.

pub(super) type Mat2 = [[f64; 2]; 2];

pub(super) fn inv2x2(m: Mat2) -> Option<Mat2> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inverse = det.recip();
    if !inverse.is_finite() {
        return None;
    }
    Some([
        [m[1][1] * inverse, -m[0][1] * inverse],
        [-m[1][0] * inverse, m[0][0] * inverse],
    ])
}

pub(super) fn mul2x2(a: Mat2, b: Mat2) -> Mat2 {
    let entry = |i: usize, j: usize| a[i][0] * b[0][j] + a[i][1] * b[1][j];
    [[entry(0, 0), entry(0, 1)], [entry(1, 0), entry(1, 1)]]
}

pub(super) fn add2x2(a: Mat2, b: Mat2) -> Mat2 {
    [
        [a[0][0] + b[0][0], a[0][1] + b[0][1]],
        [a[1][0] + b[1][0], a[1][1] + b[1][1]],
    ]
}

pub(super) fn sub2x2(a: Mat2, b: Mat2) -> Mat2 {
    add2x2(a, neg2x2(b))
}

pub(super) fn neg2x2(a: Mat2) -> Mat2 {
    scale2x2(-1.0, a)
}

pub(super) fn scale2x2(factor: f64, a: Mat2) -> Mat2 {
    a.map(|row| row.map(|v| factor * v))
}

pub(super) fn transpose2x2(a: Mat2) -> Mat2 {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}
