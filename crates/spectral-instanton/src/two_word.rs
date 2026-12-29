//! Two-word numbers, and determinants and frames of them.
//!
//! `twofloat` 0.8.4 gives up the second word in its quotient and its
//! logarithm. The quotient forms `1 − b·(1/b)` from a rounded product and is
//! good to `2⁻⁵³` only. The logarithm corrects a one-word start through
//! `exp(−x)`, whose argument reduction leaves the range of the polynomial for
//! a negative argument: above `√2` the error reaches `1.6e-11`.
//!
//! Whole columns go to the vector kernels of `rgsafemath`. The operators of
//! `twofloat` work on one number at a time, and call a function for each fused
//! multiply-add in a build for any x86-64 processor.

use crate::error::SiError;
use rgsafemath_core::{dd_axpy, dd_divide, dd_dot};
use std::ops::MulAssign;
use twofloat::consts::LN_2;
use twofloat::TwoFloat;

/// A two-word number as one word.
pub(crate) fn precise(value: TwoFloat) -> f64 {
    value.hi() + value.lo()
}

const _: () = assert!(
    size_of::<TwoFloat>() == size_of::<[f64; 2]>()
        && align_of::<TwoFloat>() == align_of::<[f64; 2]>()
);

/// The two words of every number of a column, the higher one first.
fn words(column: &[TwoFloat]) -> &[[f64; 2]] {
    // SAFETY: `TwoFloat` is `repr(C)` with the fields `hi` and `lo`, both
    // `f64`, which is the layout of `[f64; 2]`.
    unsafe { std::slice::from_raw_parts(column.as_ptr().cast(), column.len()) }
}

/// [`words`] of a column that changes.
fn words_mut(column: &mut [TwoFloat]) -> &mut [[f64; 2]] {
    // SAFETY: as in `words`, and any two `f64` make a `TwoFloat`.
    unsafe { std::slice::from_raw_parts_mut(column.as_mut_ptr().cast(), column.len()) }
}

/// `y += a x` for two columns.
pub(crate) fn add_scaled(y: &mut [TwoFloat], a: TwoFloat, x: &[TwoFloat]) {
    dd_axpy([a.hi(), a.lo()], words(x), words_mut(y));
}

/// `y /= a` for a column.
pub(crate) fn divide(y: &mut [TwoFloat], a: TwoFloat) {
    dd_divide(words_mut(y), [a.hi(), a.lo()]);
}

/// `x · y`: a compensated sum of the products without those of two lower words.
/// Its error stays below `(n / 16 + 12)² u² Σ |xᵢ yᵢ|`, `u = 2⁻⁵³`.
pub(crate) fn dot(x: &[TwoFloat], y: &[TwoFloat]) -> TwoFloat {
    let [hi, lo] = dd_dot(words(x), words(y));
    TwoFloat::new_add(hi, lo)
}

/// `a / b` to about `16 u²`, `u = 2⁻⁵³`: algorithm 17 of Joldes, Muller and
/// Popescu, ACM Trans. Math. Softw. 44(2), 15 (2017), doi:10.1145/3121432.
pub(crate) fn quotient(a: TwoFloat, b: TwoFloat) -> TwoFloat {
    let high = a.hi() / b.hi();
    let product = b * high;
    let rest = (a.hi() - product.hi()) + (a.lo() - product.lo());
    TwoFloat::new_add(high, rest / b.hi())
}

/// `ln a` for a positive `a`. The exponential behind it is good to `5e-18`
/// for a positive argument, so the logarithm is taken of whichever of `a` and
/// `1/a` lies below one.
pub(crate) fn logarithm(a: TwoFloat) -> TwoFloat {
    if a.hi() > 1.0 {
        -quotient(TwoFloat::from(1.0), a).ln()
    } else {
        a.ln()
    }
}

/// A product of two-word factors. Its power of two is apart, so it neither
/// overflows nor underflows.
///
/// The logarithm of a determinant is taken once, at the end. A sum over the
/// factors needs a logarithm for each and adds up their errors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Product {
    value: TwoFloat,
    exponent: i64,
}

impl Product {
    pub(crate) fn one() -> Self {
        Self {
            value: TwoFloat::from(1.0),
            exponent: 0,
        }
    }

    /// `ln |x|` of the product `x`.
    pub(crate) fn ln(self) -> TwoFloat {
        logarithm(self.value.abs()) + LN_2 * self.exponent as f64
    }

    /// `−1` for a negative product, `1` for any other.
    pub(crate) fn sign(self) -> i8 {
        if self.value.hi() < 0.0 {
            -1
        } else {
            1
        }
    }
}

impl MulAssign<TwoFloat> for Product {
    fn mul_assign(&mut self, factor: TwoFloat) {
        let (factor, shift) = scaled(factor);
        let (value, carry) = scaled(self.value * factor);
        self.value = value;
        self.exponent += shift + carry;
    }
}

impl MulAssign for Product {
    fn mul_assign(&mut self, other: Self) {
        *self *= other.value;
        self.exponent += other.exponent;
    }
}

/// `x` without a power of two, and that power. The magnitude of the result is
/// between `2⁻²⁵⁶` and `2²⁵⁶`, so a product of two of them is in range. The
/// scale is exact.
fn scaled(x: TwoFloat) -> (TwoFloat, i64) {
    let exponent = ((x.hi().to_bits() >> 52) & 0x7ff) as i64 - 1023;
    if exponent.abs() < 256 {
        return (x, 0);
    }
    // The inverse of a larger power is not a normal number.
    let exponent = exponent.clamp(-1022, 1022);
    let scale = f64::from_bits(((1023 - exponent) as u64) << 52);
    (x * scale, exponent)
}

/// The determinant of the row-major `n × n` matrix `a` by elimination with row
/// exchanges. `None` where no finite pivot is left.
pub(crate) fn determinant(mut a: Vec<TwoFloat>, n: usize) -> Option<Product> {
    let mut det = Product::one();
    for column in 0..n {
        let mut pivot = column;
        let mut pivot_abs = precise(a[column * n + column].abs());
        for row in (column + 1)..n {
            let candidate = precise(a[row * n + column].abs());
            if candidate > pivot_abs {
                pivot = row;
                pivot_abs = candidate;
            }
        }
        if !(pivot_abs > 0.0 && pivot_abs.is_finite()) {
            return None;
        }
        if pivot != column {
            for entry in 0..n {
                a.swap(column * n + entry, pivot * n + entry);
            }
            det *= TwoFloat::from(-1.0);
        }
        let diagonal = a[column * n + column];
        det *= diagonal;
        let (above, below) = a.split_at_mut((column + 1) * n);
        let pivot_row = &above[column * n + column + 1..];
        for row in below.chunks_exact_mut(n) {
            let factor = quotient(row[column], diagonal);
            add_scaled(&mut row[column + 1..], -factor, pivot_row);
        }
    }
    Some(det)
}

/// What [`orthonormalise`] does to column `j`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FrameStep {
    /// Column `j` loses `factor` times column `i`, with `i < j`.
    Subtract {
        j: usize,
        i: usize,
        factor: TwoFloat,
    },
    /// Column `j` is divided by `norm`.
    Divide { j: usize, norm: TwoFloat },
}

impl FrameStep {
    /// Do the same to the columns of `other`.
    pub(crate) fn apply(self, other: &mut [Vec<TwoFloat>]) {
        match self {
            Self::Subtract { j, i, factor } => {
                let (done, rest) = other.split_at_mut(j);
                add_scaled(&mut rest[0], -factor, &done[i]);
            }
            Self::Divide { j, norm } => divide(&mut other[j], norm),
        }
    }
}

/// Orthonormalise the columns that `top` and `bottom` hold the two halves of,
/// by two Gram-Schmidt passes, and return the determinant of the triangular
/// factor. `follow` gets every step for the columns that go along.
pub(crate) fn orthonormalise(
    top: &mut [Vec<TwoFloat>],
    bottom: &mut [Vec<TwoFloat>],
    mut follow: impl FnMut(FrameStep) -> Result<(), SiError>,
) -> Result<Product, SiError> {
    let mut det = Product::one();
    for j in 0..top.len() {
        for _pass in 0..2 {
            for i in 0..j {
                let factor = dot(&top[i], &top[j]) + dot(&bottom[i], &bottom[j]);
                let step = FrameStep::Subtract { j, i, factor };
                step.apply(top);
                step.apply(bottom);
                follow(step)?;
            }
        }
        let norm = (dot(&top[j], &top[j]) + dot(&bottom[j], &bottom[j])).sqrt();
        let length = precise(norm);
        if !(length > 0.0 && length.is_finite()) {
            return Err(SiError::runtime(
                "a propagated fluctuation column collapsed",
            ));
        }
        det *= norm;
        let step = FrameStep::Divide { j, norm };
        step.apply(top);
        step.apply(bottom);
        follow(step)?;
    }
    Ok(det)
}

/// An orthonormal basis of the complement of the orthonormal columns `q` in
/// `dim` dimensions, row-major with one basis vector in each column.
pub(crate) fn complement(q: &[Vec<TwoFloat>], dim: usize) -> Result<Vec<TwoFloat>, SiError> {
    let kept = dim
        .checked_sub(q.len())
        .ok_or_else(|| SiError::value("more zero modes than propagated directions"))?;
    let mut basis = q.to_vec();
    // The squared length of the part of each coordinate axis outside the span.
    let mut outside = vec![TwoFloat::from(1.0); dim];
    let take_out = |outside: &mut [TwoFloat], column: &[TwoFloat]| {
        for (rest, value) in outside.iter_mut().zip(column) {
            *rest -= *value * *value;
        }
    };
    for column in &basis {
        take_out(&mut outside, column);
    }
    for _ in 0..kept {
        // The coordinate axis that keeps most of its length.
        let mut best = 0;
        for axis in 1..dim {
            if precise(outside[axis]) > precise(outside[best]) {
                best = axis;
            }
        }
        let mut column = vec![TwoFloat::from(0.0); dim];
        column[best] = TwoFloat::from(1.0);
        for _pass in 0..2 {
            for vector in &basis {
                let projection = dot(vector, &column);
                add_scaled(&mut column, -projection, vector);
            }
        }
        let square = dot(&column, &column);
        let length = precise(square);
        if !(length > 0.0 && length.is_finite()) {
            return Err(SiError::runtime(
                "the complement lost its independent direction",
            ));
        }
        divide(&mut column, square.sqrt());
        take_out(&mut outside, &column);
        basis.push(column);
    }
    let columns = &basis[q.len()..];
    Ok((0..dim)
        .flat_map(|i| columns.iter().map(move |column| column[i]))
        .collect())
}

/// Add the `value` at the last of `nodes` to a table of Neville's scheme:
/// `table[i]` is the value at zero of the polynomial through the nodes from `i`
/// on. Returns the one through all nodes before.
pub(crate) fn extrapolate(
    table: &mut Vec<TwoFloat>,
    nodes: &[TwoFloat],
    value: TwoFloat,
) -> Option<TwoFloat> {
    let previous = table.first().copied();
    table.push(value);
    let top = table.len() - 1;
    for i in (0..top).rev() {
        let correction = (table[i + 1] - table[i]) * nodes[top];
        table[i] = table[i + 1] + quotient(correction, nodes[i] - nodes[top]);
    }
    previous
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgsafemath_core::exact_dot_f64;
    use twofloat::consts::LN_10;

    #[test]
    fn a_column_goes_to_the_kernels_with_the_higher_word_first() {
        let tiny = 2.0_f64.powi(-60);
        let mut column = vec![TwoFloat::new_add(1.0, tiny), TwoFloat::new_add(-3.0, tiny)];
        assert_eq!(words(&column), [[1.0, tiny], [-3.0, tiny]]);
        words_mut(&mut column)[1] = [5.0, -tiny];
        assert_eq!((column[1].hi(), column[1].lo()), (5.0, -tiny));
    }

    #[test]
    fn a_column_gets_the_bits_that_its_numbers_get_one_by_one() {
        let bits = |column: &[TwoFloat]| -> Vec<_> {
            let words = |x: &TwoFloat| (x.hi().to_bits(), x.lo().to_bits());
            column.iter().map(words).collect()
        };
        let number = |k: usize| TwoFloat::from(2.0 + 0.37 * k as f64).sqrt();
        for n in 0..20 {
            let x: Vec<_> = (0..n).map(number).collect();
            let y: Vec<_> = (0..n).map(|k| -number(3 * k + 1)).collect();
            let a = number(n + 7);
            let mut sum = y.clone();
            add_scaled(&mut sum, a, &x);
            let want: Vec<_> = x.iter().zip(&y).map(|(x, y)| *y + a * *x).collect();
            assert_eq!(bits(&sum), bits(&want), "{n} sums");
            let mut ratio = y.clone();
            divide(&mut ratio, a);
            let want: Vec<_> = y.iter().map(|y| quotient(*y, a)).collect();
            assert_eq!(bits(&ratio), bits(&want), "{n} ratios");
            let want = x.iter().zip(&y).map(|(x, y)| *x * *y);
            let error = want.fold(dot(&x, &y), |rest, product| rest - product);
            assert!(error.hi().abs() < 1e-29, "{n} products: {:e}", error.hi());
        }
    }

    #[test]
    fn a_quotient_keeps_the_second_word() {
        let bound = 16.0 * (0.5 * f64::EPSILON).powi(2);
        for k in 1..400 {
            let a = TwoFloat::from(1.0 + f64::from(k)).sqrt();
            let b = TwoFloat::from(2.0 + 0.37 * f64::from(k)).sqrt();
            for (a, b) in [(a, b), (b, a), (-a, b), (a * b, -b)] {
                let q = quotient(a, b);
                // `a − q b`, rounded once.
                let defect = exact_dot_f64(
                    &[a.hi(), a.lo(), -q.hi(), -q.hi(), -q.lo(), -q.lo()],
                    &[1.0, 1.0, b.hi(), b.lo(), b.hi(), b.lo()],
                );
                assert!(defect.abs() <= bound * a.hi().abs(), "{k}: {defect:e}");
            }
        }
    }

    #[test]
    fn a_logarithm_keeps_the_second_word_on_both_sides_of_one() {
        for k in -40..=40 {
            let exact = LN_2 * f64::from(k);
            let error = logarithm(TwoFloat::from(2.0_f64.powi(k))) - exact;
            assert!(error.hi().abs() < 1e-17, "2^{k}: {:e}", error.hi());
        }
        // Powers of ten up to the last one binary64 holds.
        for k in 0..=22 {
            let power = TwoFloat::from(10.0_f64.powi(k));
            let exact = LN_10 * f64::from(k);
            for error in [
                logarithm(power) - exact,
                logarithm(quotient(TwoFloat::from(1.0), power)) + exact,
            ] {
                assert!(error.hi().abs() < 1e-17, "10^{k}: {:e}", error.hi());
            }
        }
    }

    #[test]
    fn a_product_keeps_its_logarithm_outside_the_range_of_binary64() {
        for range in [-1074..=-1, 0..=1021, -1074..=1021] {
            let mut whole = Product::one();
            let mut parts = [Product::one(); 2];
            let (mut factors, mut twos) = (0.0, 0.0);
            for k in range {
                // `−5·2ᵏ` is exact down to the smallest number.
                let half = k / 2;
                let factor = -5.0 * 2.0_f64.powi(half) * 2.0_f64.powi(k - half);
                whole *= TwoFloat::from(factor);
                parts[usize::from(k % 3 == 0)] *= TwoFloat::from(factor);
                factors += 1.0;
                twos += f64::from(k);
            }
            let [mut joined, rest] = parts;
            joined *= rest;
            let exact = LN_10 * factors + LN_2 * (twos - factors);
            for product in [whole, joined] {
                let error = product.ln() - exact;
                assert!(error.hi().abs() < 1e-17, "{factors}: {:e}", error.hi());
                assert_eq!(product.sign(), if factors % 2.0 == 0.0 { 1 } else { -1 });
            }
        }
    }

    #[test]
    fn a_determinant_has_the_sign_and_the_size_of_the_matrix() {
        let two = |values: &[f64]| -> Vec<TwoFloat> {
            values.iter().copied().map(TwoFloat::from).collect()
        };
        // Row exchanges, and entries whose product leaves the range of binary64.
        for (matrix, n, size, sign) in [
            (vec![0.0, 2.0, 3.0, 4.0], 2, 6.0_f64, -1),
            (
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0],
                3,
                3.0,
                -1,
            ),
            (vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], 3, 1.0, 1),
            (vec![], 0, 1.0, 1),
        ] {
            let det = determinant(two(&matrix), n).expect("a regular matrix");
            assert_eq!(det.sign(), sign, "{matrix:?}");
            assert!((precise(det.ln()) - size.ln()).abs() < 1e-15, "{matrix:?}");
        }
        let huge = determinant(two(&[1e200, 0.0, 0.0, 1e300]), 2).expect("a regular matrix");
        let error = precise(huge.ln()) / (500.0 * 10.0_f64.ln()) - 1.0;
        assert!(error.abs() < 1e-15, "{error:e}");
        assert!(determinant(two(&[1.0, 2.0, 2.0, 4.0]), 2).is_none());
        assert!(determinant(two(&[f64::NAN]), 1).is_none());
    }

    #[test]
    fn columns_that_go_along_get_the_steps_of_the_frame() {
        let column = |values: [f64; 2]| values.map(TwoFloat::from).to_vec();
        let mut top = vec![column([3.0, 1.0]), column([1.0, 2.0])];
        let mut bottom = vec![column([0.5, 0.0]), column([-1.0, 4.0])];
        // The top half once more: it goes along with the same steps.
        let mut along = top.clone();
        // `|u|²|v|² − (u·v)²` of the two whole columns.
        let gram = 10.25 * 22.0 - 4.5 * 4.5_f64;
        let det = orthonormalise(&mut top, &mut bottom, |step| {
            step.apply(&mut along);
            Ok(())
        })
        .expect("two independent columns");
        assert!((precise(det.ln()) - 0.5 * gram.ln()).abs() < 1e-15);
        for (a, b) in top.iter().flatten().zip(along.iter().flatten()) {
            assert_eq!(
                (a.hi().to_bits(), a.lo().to_bits()),
                (b.hi().to_bits(), b.lo().to_bits())
            );
        }
        for (i, j, want) in [(0, 0, 1.0), (0, 1, 0.0), (1, 1, 1.0)] {
            let mut sum = TwoFloat::from(-want);
            for a in 0..2 {
                sum += top[i][a] * top[j][a] + bottom[i][a] * bottom[j][a];
            }
            assert!(sum.hi().abs() < 1e-29, "{i} {j}: {:e}", sum.hi());
        }
        let mut dependent = vec![column([1.0, 0.0]), column([2.0, 0.0])];
        let mut zeros = vec![column([0.0; 2]); 2];
        let err = orthonormalise(&mut dependent, &mut zeros, |_| Ok(()))
            .expect_err("a dependent column collapses");
        assert!(err.to_string().contains("collapsed"), "{err}");
    }

    #[test]
    fn a_complement_is_orthonormal_to_the_given_columns() {
        let given: Vec<TwoFloat> = [0.6_f64, 0.0, 0.8].map(TwoFloat::from).to_vec();
        let norm = given
            .iter()
            .fold(TwoFloat::from(0.0), |sum, a| sum + *a * *a)
            .sqrt();
        let given: Vec<TwoFloat> = given.iter().map(|a| quotient(*a, norm)).collect();
        let basis = complement(std::slice::from_ref(&given), 3).expect("two directions are left");
        assert_eq!(basis.len(), 6);
        let column = |j: usize| (0..3).map(|i| basis[i * 2 + j]).collect::<Vec<_>>();
        let columns = [given, column(0), column(1)];
        for i in 0..3 {
            for j in 0..=i {
                let want = if i == j { 1.0 } else { 0.0 };
                let sum = columns[i]
                    .iter()
                    .zip(&columns[j])
                    .fold(TwoFloat::from(-want), |sum, (a, b)| sum + *a * *b);
                assert!(sum.hi().abs() < 1e-29, "{i} {j}: {:e}", sum.hi());
            }
        }
        assert!(complement(&columns, 2).is_err());
    }

    #[test]
    fn a_complement_leaves_out_the_axes_that_the_columns_fill() {
        let [zero, one] = [0.0, 1.0].map(TwoFloat::from);
        let basis = complement(&[vec![one, zero, zero]], 3).expect("two directions are left");
        assert_eq!(basis, [zero, zero, one, zero, zero, one]);
        // What 29 columns leave of each of 30 axes is a thirtieth of its square.
        let flat = vec![quotient(one, TwoFloat::from(30.0).sqrt()); 30];
        let others = complement(std::slice::from_ref(&flat), 30).expect("29 directions are left");
        let others: Vec<Vec<TwoFloat>> = (0..29)
            .map(|j| (0..30).map(|i| others[i * 29 + j]).collect())
            .collect();
        let last = complement(&others, 30).expect("one direction is left");
        for (value, want) in last.iter().zip(&flat) {
            let error = (*value - *want).hi();
            assert!(error.abs() < 1e-29, "{error:e}");
        }
    }

    #[test]
    fn an_extrapolation_is_exact_for_a_polynomial() {
        // `3 − 2x + 5x² − x³` at four nodes: the last extrapolant is its value at zero.
        let nodes = [1.0, 0.25, 0.125, 0.0625].map(TwoFloat::from);
        let mut table = Vec::new();
        let mut last = None;
        for (level, x) in nodes.iter().enumerate() {
            let value = ((-*x + 5.0) * *x - 2.0) * *x + 3.0;
            let previous = extrapolate(&mut table, &nodes[..=level], value);
            assert_eq!(previous.map(precise), last);
            last = table.first().copied().map(precise);
        }
        assert!((table[0] - 3.0).hi().abs() < 1e-29, "{:?}", table[0]);
    }
}
