//! The reflection that carries the first leg of the half period into the
//! second one.
//!
//! An orbit over a symmetric barrier runs out of the first turning point as it
//! runs into the second one. In a molecule the two are one structure with some
//! equal atoms exchanged, turned in space. Every exchange of equal atoms and
//! every turn leaves the energy as it is, and the turning point fixes the rest
//! of the orbit. So the two structures are enough to find the reflection,
//! without a call of the surface.
//!
//! What comes from here is a guess. What it does to `ln κ` is measured in
//! [`crate::sector_det::SectorDet::reflection_error`].

use crate::error::SiError;
use crate::linalg;

/// Largest distance between the image of a structure and the structure that it
/// should be, over the distance between the turning points. A looser limit
/// would cost products on orbits that are not symmetric, and no accuracy.
const LARGEST_MISFIT: f64 = 1.0e-3;

/// Share of the determinant's tolerance that the reflection may take. The
/// tolerances of the determinant and the orbit already fill the bar of a rate.
pub(super) const ERROR_SHARE: f64 = 0.1;

/// The propagated coordinates: `basis` is `masses.len() × dim`, orthonormal in
/// mass-weighted Cartesians.
#[derive(Clone, Copy)]
pub(super) struct Propagated<'a> {
    pub(super) masses: &'a [f64],
    pub(super) basis: &'a [f64],
    pub(super) dim: usize,
}

/// An exchange of atoms: `swap[a]` is the atom that takes the place of `a`.
type Swap = Vec<usize>;

/// The reflection of a molecule that is free to turn, `dim × dim`: equal atoms
/// change places and the molecule turns, possibly into its mirror image. `None`
/// where that does not map each of the turning points `ends` onto the other.
pub(super) fn of_atoms(
    space: Propagated<'_>,
    ends: [&[f64]; 2],
) -> Result<Option<Vec<f64>>, SiError> {
    let Some((misfit, swap, turn)) = own_image(space.masses, ends)? else {
        return Ok(None);
    };
    eprintln!("the orbit is its own mirror image to {misfit:.1e} bohr, with the atoms {swap:?}");
    let Propagated { basis, dim, .. } = space;
    let mut matrix = vec![0.0; dim * dim];
    for (a, &b) in swap.iter().enumerate() {
        for (rc, along) in turn.iter().enumerate() {
            let (to, from) = (3 * b + rc / 3, 3 * a + rc % 3);
            for i in 0..dim {
                for j in 0..dim {
                    matrix[i * dim + j] += basis[to * dim + i] * along * basis[from * dim + j];
                }
            }
        }
    }
    Ok(Some(matrix))
}

/// The reflection of the molecule in all its coordinates, see [`of_atoms`]. `None` where the
/// turning points `ends` are not one structure.
pub(crate) fn of_coordinates(
    masses: &[f64],
    ends: [&[f64]; 2],
) -> Result<Option<Vec<f64>>, SiError> {
    let d = masses.len();
    Ok(own_image(masses, ends)?.map(|(_, swap, turn)| {
        let mut matrix = vec![0.0; d * d];
        for (a, &b) in swap.iter().enumerate() {
            for (rc, along) in turn.iter().enumerate() {
                matrix[(3 * b + rc / 3) * d + 3 * a + rc % 3] = *along;
            }
        }
        matrix
    }))
}

/// How well the exchange and the turn that go with it map the turning points `ends` onto each
/// other, where they do.
fn own_image(masses: &[f64], ends: [&[f64]; 2]) -> Result<Option<(f64, Swap, [f64; 9])>, SiError> {
    let weights: Vec<f64> = masses.iter().step_by(3).copied().collect();
    let shapes = ends.map(|x| centred(x, &weights));
    let limit = LARGEST_MISFIT * distance(&shapes[0], &shapes[1]);
    let mut best: Option<(f64, Swap, [f64; 9])> = None;
    for swap in swaps(&weights, &shapes, limit) {
        let turn = turn_of(&swap, &weights, &shapes)?;
        let misfit = misfit(&swap, &turn, &shapes);
        if misfit <= limit && best.as_ref().is_none_or(|(least, ..)| misfit < *least) {
            best = Some((misfit, swap, turn));
        }
    }
    Ok(best)
}

/// The reflection of a model without atoms, which turns only the direction from
/// one of the turning points `ends` to the other around. `None` where the two
/// are not equally far from the saddle in mass-weighted coordinates.
pub(super) fn of_ends(
    space: Propagated<'_>,
    saddle: &[f64],
    ends: [&[f64]; 2],
) -> Option<Vec<f64>> {
    let Propagated { masses, basis, dim } = space;
    let from_saddle = |x: &[f64]| -> Vec<f64> {
        (0..dim)
            .map(|i| {
                (0..masses.len())
                    .map(|a| basis[a * dim + i] * masses[a].sqrt() * (x[a] - saddle[a]))
                    .sum()
            })
            .collect()
    };
    let [start, end] = ends.map(from_saddle);
    let apart = distance(&start, &end);
    let size = |x: &[f64]| x.iter().map(|q| q * q).sum::<f64>().sqrt();
    let odd = (size(&start) - size(&end)).abs();
    if !(apart > 0.0 && odd <= LARGEST_MISFIT * apart) {
        return None;
    }
    let along: Vec<f64> = end
        .iter()
        .zip(&start)
        .map(|(b, a)| (b - a) / apart)
        .collect();
    Some(
        (0..dim * dim)
            .map(|ij| {
                let (i, j) = (ij / dim, ij % dim);
                f64::from(u8::from(i == j)) - 2.0 * along[i] * along[j]
            })
            .collect(),
    )
}

fn distance(x: &[f64], y: &[f64]) -> f64 {
    let squares = x.iter().zip(y).map(|(a, b)| (a - b).powi(2));
    squares.sum::<f64>().sqrt()
}

/// `x` about its centre of mass.
fn centred(x: &[f64], weights: &[f64]) -> Vec<f64> {
    let total: f64 = weights.iter().sum();
    let mut centre = [0.0; 3];
    for (atom, weight) in x.chunks_exact(3).zip(weights) {
        for (c, q) in centre.iter_mut().zip(atom) {
            *c += weight * q / total;
        }
    }
    x.iter()
        .enumerate()
        .map(|(i, q)| q - centre[i % 3])
        .collect()
}

/// Every way to leave atoms where they are or to exchange pairs of equal ones
/// that takes the distances within one turning point to those within the other,
/// each to `2 · limit`.
fn swaps(weights: &[f64], shapes: &[Vec<f64>; 2], limit: f64) -> Vec<Swap> {
    let apart = |x: &[f64], a: usize, b: usize| distance(&x[3 * a..][..3], &x[3 * b..][..3]);
    let fits = |swap: &[Option<usize>], a: usize, b: usize| {
        weights[a] == weights[b]
            && (0..swap.len()).all(|c| {
                let image = match c {
                    _ if c == a => Some(b),
                    _ if c == b => Some(a),
                    _ => swap[c],
                };
                image.is_none_or(|e| {
                    let gap = |from: usize, to: usize| {
                        (apart(&shapes[from], a, c) - apart(&shapes[to], b, e)).abs()
                    };
                    gap(0, 1).max(gap(1, 0)) <= 2.0 * limit
                })
            })
    };
    let mut found = Vec::new();
    extend(&mut vec![None; weights.len()], &fits, &mut found);
    found
}

/// Completes `swap` in every way that `fits`.
fn extend(
    swap: &mut Vec<Option<usize>>,
    fits: &dyn Fn(&[Option<usize>], usize, usize) -> bool,
    found: &mut Vec<Swap>,
) {
    let Some(a) = swap.iter().position(Option::is_none) else {
        found.push(swap.iter().flatten().copied().collect());
        return;
    };
    for b in a..swap.len() {
        if swap[b].is_none() && fits(swap, a, b) {
            (swap[a], swap[b]) = (Some(b), Some(a));
            extend(swap, fits, found);
            (swap[a], swap[b]) = (None, None);
        }
    }
}

/// The turn that brings the structures closest to their images once the atoms
/// have changed places. `shapes` are each other's images.
///
/// Turning twice is no turn, so the matrix is symmetric with eigenvalues `±1`.
/// Among those the sum of the squared distances is least for the signs of the
/// eigenvalues of the symmetric part of `Σ m x' xᵀ`. A direction in which
/// neither structure extends has no sign, and both serve.
fn turn_of(swap: &[usize], weights: &[f64], shapes: &[Vec<f64>; 2]) -> Result<[f64; 9], SiError> {
    let mut cross = [0.0; 9];
    for (shape, image) in shapes.iter().zip(shapes.iter().rev()) {
        for (a, &b) in swap.iter().enumerate() {
            for (rc, sum) in cross.iter_mut().enumerate() {
                let (r, c) = (rc / 3, rc % 3);
                *sum += weights[a] * image[3 * b + r] * shape[3 * a + c];
            }
        }
    }
    let even: Vec<f64> = (0..9)
        .map(|rc| 0.5 * (cross[rc] + cross[3 * (rc % 3) + rc / 3]))
        .collect();
    let (values, vectors) = linalg::eigh(&even, 3)?;
    let largest = values.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    let mut turn = [0.0; 9];
    for (k, value) in values.iter().enumerate() {
        let sign = if *value < -1.0e-9 * largest {
            -1.0
        } else {
            1.0
        };
        for (rc, sum) in turn.iter_mut().enumerate() {
            *sum += sign * vectors[3 * (rc / 3) + k] * vectors[3 * (rc % 3) + k];
        }
    }
    Ok(turn)
}

/// Largest distance of an atom from the place that the reflection gives it.
fn misfit(swap: &[usize], turn: &[f64; 9], shapes: &[Vec<f64>; 2]) -> f64 {
    let mut worst = 0.0_f64;
    for (shape, image) in shapes.iter().zip(shapes.iter().rev()) {
        for (a, &b) in swap.iter().enumerate() {
            let turned: [f64; 3] =
                std::array::from_fn(|r| (0..3).map(|c| turn[3 * r + c] * shape[3 * a + c]).sum());
            worst = worst.max(distance(&turned, &image[3 * b..][..3]));
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pes::noise_place;
    use crate::cold::{
        cold_ln_kappa_with_options, cold_ln_kappa_with_symmetry, ColdOptions, ColdRate, ColdSystem,
        QuarterSymmetry,
    };
    use crate::node_hessians::with_noise;
    use crate::spectral::KB_DEFAULT;
    use crate::{Pes, PesDeriv};

    /// Mass-weighted Cartesians without a frame.
    fn cartesian(masses: &[f64]) -> Vec<f64> {
        let d = masses.len();
        (0..d * d)
            .map(|ij| f64::from(u8::from(ij / d == ij % d)))
            .collect()
    }

    /// `x` turned about `(1, 2, 2)/3` by `angle` and moved.
    fn placed(x: &[f64], angle: f64) -> Vec<f64> {
        let axis = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
        let (sin, cos) = angle.sin_cos();
        x.chunks_exact(3)
            .flat_map(|r| {
                let along: f64 = r.iter().zip(axis).map(|(q, e)| q * e).sum();
                let cross = [
                    axis[1] * r[2] - axis[2] * r[1],
                    axis[2] * r[0] - axis[0] * r[2],
                    axis[0] * r[1] - axis[1] * r[0],
                ];
                std::array::from_fn::<f64, 3, _>(|c| {
                    cos * r[c] + sin * cross[c] + (1.0 - cos) * along * axis[c] + 0.3 * c as f64
                })
            })
            .collect()
    }

    fn matrix_for(weights: &[f64], ends: [&[f64]; 2]) -> Option<Vec<f64>> {
        let masses: Vec<f64> = weights.iter().flat_map(|m| [*m; 3]).collect();
        let basis = cartesian(&masses);
        let space = Propagated {
            masses: &masses,
            basis: &basis,
            dim: masses.len(),
        };
        of_atoms(space, ends).expect("three by three matrices")
    }

    /// `HO··H··OH` with the two hydroxyls twisted and the bridge moved by
    /// `shift` from the middle.
    fn hydroxyls(shift: f64) -> Vec<f64> {
        vec![
            -2.3, 0.0, 0.0, 2.3, 0.0, 0.0, shift, 0.1, 0.0, -2.8, 1.2, 1.1, 2.8, 1.2, -1.1,
        ]
    }
    const HYDROXYLS: [f64; 5] = [16.0, 16.0, 1.0, 1.0, 1.0];

    #[test]
    fn a_transfer_between_equal_partners_is_reflected_however_it_is_turned() {
        for angle in [0.0, 0.4, 2.0, 3.0] {
            let [start, end] = [-0.6, 0.6].map(|shift| placed(&hydroxyls(shift), angle));
            let middle = placed(&hydroxyls(0.0), angle);
            let matrix = matrix_for(&HYDROXYLS, [&start, &end]).expect("a reflection");
            let d = middle.len();
            for i in 0..d {
                for j in 0..d {
                    let twice: f64 = (0..d).map(|k| matrix[i * d + k] * matrix[k * d + j]).sum();
                    let one = f64::from(u8::from(i == j));
                    assert!((twice - one).abs() < 1.0e-12);
                    assert!((matrix[i * d + j] - matrix[j * d + i]).abs() < 1.0e-12);
                }
            }
            let mass = |a: usize| HYDROXYLS[a / 3].sqrt();
            for i in 0..d {
                let image: f64 = (0..d)
                    .map(|j| matrix[i * d + j] * mass(j) * (start[j] - middle[j]))
                    .sum();
                assert!((image - mass(i) * (end[i] - middle[i])).abs() < 1.0e-9);
            }
        }
    }

    #[test]
    fn nothing_is_reflected_where_the_two_ends_differ() {
        let (start, end) = (hydroxyls(-0.6), hydroxyls(0.6));
        let isotope = [16.0, 16.0, 1.0, 1.0, 2.0];
        assert!(matrix_for(&isotope, [&start, &end]).is_none());
        assert!(matrix_for(&HYDROXYLS, [&start, &hydroxyls(0.59)]).is_none());
        let mut bent = end;
        bent[10] += 0.02;
        assert!(matrix_for(&HYDROXYLS, [&start, &bent]).is_none());
    }

    #[test]
    fn an_inversion_exchanges_no_atoms() {
        let pyramid = |h: f64| -> Vec<f64> {
            let corner = |k: f64| {
                let angle = 2.0 * std::f64::consts::FRAC_PI_3 * k;
                [1.9 * angle.cos(), 1.9 * angle.sin(), h]
            };
            let hydrogens = [0.0, 1.0, 2.0].map(corner).concat();
            [vec![0.0, 0.0, -0.2 * h], hydrogens].concat()
        };
        let weights = [14.0, 1.0, 1.0, 1.0];
        let matrix = matrix_for(&weights, [&pyramid(-0.6), &pyramid(0.6)]).expect("a reflection");
        for i in 0..12 {
            for j in 0..12 {
                let mirror = match (i == j, i % 3) {
                    (true, 2) => -1.0,
                    (true, _) => 1.0,
                    _ => 0.0,
                };
                assert!((matrix[12 * i + j] - mirror).abs() < 1.0e-12, "{i} {j}");
            }
        }
    }

    #[test]
    fn a_model_is_reflected_along_its_two_ends() {
        let masses = [1.0, 4.0];
        let basis = cartesian(&masses);
        let space = Propagated {
            masses: &masses,
            basis: &basis,
            dim: 2,
        };
        let matrix = |end: [f64; 2]| of_ends(space, &[0.5, 0.0], [&[-0.5, 0.1], &end]);
        assert_eq!(matrix([1.5, 0.1]), Some(vec![-1.0, 0.0, 0.0, 1.0]));
        assert_eq!(matrix([1.6, 0.1]), None);
        assert_eq!(matrix([-0.5, 0.1]), None);
    }

    /// A hydrogen that goes from one heavy atom to an equal one, in a bent
    /// molecule: a barrier in the difference `u` of its two bonds, and springs
    /// for their sum and for the distance of the heavy atoms.
    struct Transfer {
        /// Share of the barrier that the heavy atoms feel differently.
        tilt: f64,
        /// Noise of the Hessian, the same at a repeated geometry.
        noise: f64,
        seed: u64,
        products: u64,
    }

    /// Hydrogen between the two heavy atoms.
    const HYDROGEN: [f64; 3] = [16.0, 1.0, 16.0];
    const SADDLE: [f64; 9] = [-2.2, 0.0, 0.0, 0.0, 0.6, 0.0, 2.2, 0.0, 0.0];
    const PAIRS: [(usize, usize); 3] = [(0, 1), (1, 2), (0, 2)];
    const HEIGHT: f64 = 0.02;

    impl Transfer {
        fn new(tilt: f64) -> Self {
            Self {
                tilt,
                noise: 0.0,
                seed: 0,
                products: 0,
            }
        }

        /// Energy, and its first and second derivatives in the distances.
        fn jet(&self, r: [f64; 3]) -> (f64, [f64; 3], [[f64; 3]; 3]) {
            let (sum, bend, tilt) = (2.0 * 2.2_f64.hypot(0.6), 0.2, self.tilt);
            let (spring, frame) = (0.3, 0.1);
            let y = r[0] - r[1];
            let bell = HEIGHT * (-y * y).exp();
            let v = bell * (1.0 + tilt * y.powi(3));
            let inner = -2.0 * y + 3.0 * tilt * y * y - 2.0 * tilt * y.powi(4);
            let slope = bell * inner;
            let curve = bell * (-2.0 + 6.0 * tilt * y - 8.0 * tilt * y.powi(3) - 2.0 * y * inner);
            let (q, t) = (r[0] + r[1] - sum - bend * y * y, r[2] - 4.4);
            // Along `y`, the sum of the bonds, and the frame.
            let g = [slope - 2.0 * bend * y * spring * q, spring * q, frame * t];
            let yy = curve - 2.0 * bend * spring * q + 4.0 * bend * bend * y * y * spring;
            let ys = -2.0 * bend * y * spring;
            (
                v + 0.5 * spring * q * q + 0.5 * frame * t * t,
                [g[1] + g[0], g[1] - g[0], g[2]],
                [
                    [yy + 2.0 * ys + spring, spring - yy, 0.0],
                    [spring - yy, yy - 2.0 * ys + spring, 0.0],
                    [0.0, 0.0, frame],
                ],
            )
        }

        /// Length and direction of each pair.
        fn pairs(x: &[f64]) -> [(f64, [f64; 3]); 3] {
            PAIRS.map(|(a, b)| {
                let along: [f64; 3] = std::array::from_fn(|c| x[3 * b + c] - x[3 * a + c]);
                let r = distance(&along, &[0.0; 3]);
                (r, along.map(|q| q / r))
            })
        }

        fn gradient(&self, x: &[f64]) -> (f64, Vec<f64>) {
            let pairs = Self::pairs(x);
            let (energy, slopes, _) = self.jet(pairs.map(|(r, _)| r));
            let mut gradient = vec![0.0; 9];
            for (((a, b), (_, e)), slope) in PAIRS.into_iter().zip(pairs).zip(slopes) {
                for c in 0..3 {
                    gradient[3 * a + c] -= slope * e[c];
                    gradient[3 * b + c] += slope * e[c];
                }
            }
            (energy, gradient)
        }
    }

    impl Pes for Transfer {
        fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
            let values: Vec<_> = xs[..n * d].chunks(d).map(|x| self.gradient(x)).collect();
            PesDeriv {
                energy: values.iter().map(|(energy, _)| *energy).collect(),
                gradient: (deriv >= 1).then(|| {
                    values
                        .into_iter()
                        .flat_map(|(_, gradient)| gradient)
                        .collect()
                }),
                hessian: None,
            }
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.products += 1;
            let pairs = Self::pairs(x);
            let (_, slopes, curves) = self.jet(pairs.map(|(r, _)| r));
            let apart = PAIRS
                .map(|(a, b)| -> [f64; 3] { std::array::from_fn(|c| v[3 * b + c] - v[3 * a + c]) });
            let stretch: [f64; 3] =
                std::array::from_fn(|p| (0..3).map(|c| pairs[p].1[c] * apart[p][c]).sum());
            let mut product = vec![0.0; 9];
            for (p, (a, b)) in PAIRS.into_iter().enumerate() {
                let (r, e) = pairs[p];
                let slope: f64 = (0..3).map(|q| curves[p][q] * stretch[q]).sum();
                for c in 0..3 {
                    let pull = slope * e[c] + slopes[p] * (apart[p][c] - e[c] * stretch[p]) / r;
                    product[3 * a + c] -= pull;
                    product[3 * b + c] += pull;
                }
            }
            if self.noise > 0.0 {
                let state = x.iter().fold(self.seed, |state, q| {
                    state.rotate_left(7).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ noise_place(*q)
                });
                let noise = with_noise(&[0.0; 81], x, true, self.noise, state)?;
                for (value, row) in product.iter_mut().zip(noise.chunks_exact(9)) {
                    *value += row.iter().zip(v).map(|(n, v)| n * v).sum::<f64>();
                }
            }
            Ok(product)
        }
    }

    /// `ln κ` at `kelvin` and the products it took. `symmetry` is `None` for
    /// the function that chooses it.
    fn transfer(
        pes: &mut Transfer,
        weights: [f64; 3],
        kelvin: f64,
        symmetry: Option<QuarterSymmetry>,
    ) -> Result<(ColdRate, u64), SiError> {
        let masses: Vec<f64> = weights.iter().flat_map(|m| [1822.89 * m; 3]).collect();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &SADDLE,
            e_ts: HEIGHT,
            molecule: true,
            periodic: false,
        };
        let beta = 1.0 / (KB_DEFAULT * kelvin);
        let options = ColdOptions::default();
        let before = pes.products;
        let rate = match symmetry {
            Some(symmetry) => cold_ln_kappa_with_symmetry(pes, &system, beta, options, symmetry),
            None => cold_ln_kappa_with_options(pes, &system, beta, options),
        }?;
        Ok((rate, pes.products - before))
    }

    fn agree(a: &ColdRate, b: &ColdRate) -> bool {
        (a.log_kappa - b.log_kappa).abs() <= a.bar + b.bar
    }

    #[test]
    fn a_molecule_takes_its_reflection_without_being_asked() -> Result<(), SiError> {
        for kelvin in [300.0, 200.0, 120.0] {
            let mut pes = Transfer::new(0.0);
            let (half, all) = transfer(
                &mut pes,
                HYDROGEN,
                kelvin,
                Some(QuarterSymmetry::HalfPeriod),
            )?;
            let (rate, fewer) = transfer(&mut pes, HYDROGEN, kelvin, None)?;
            assert_eq!(half.symmetry_bar, 0.0);
            assert!(rate.symmetry_bar > 0.0, "{kelvin} K");
            assert!(agree(&rate, &half), "{kelvin} K");
            assert!(fewer < all, "{kelvin} K: {fewer} of {all}");
            assert_eq!(rate.hvps, fewer);
        }
        Ok(())
    }

    #[test]
    fn a_molecule_without_a_reflection_keeps_its_rate_to_the_last_bit() -> Result<(), SiError> {
        let isotopes = [16.0, 1.0, 18.0];
        let mut pes = Transfer::new(0.0);
        let half = transfer(&mut pes, isotopes, 200.0, Some(QuarterSymmetry::HalfPeriod))?;
        let rate = transfer(&mut pes, isotopes, 200.0, None)?;
        assert_eq!(rate, half);
        Ok(())
    }

    /// The atoms weigh the same and the surface tells them apart, as a force
    /// field may.
    #[test]
    fn equal_atoms_in_different_places_leave_no_error_beyond_the_bar() -> Result<(), SiError> {
        let mut reflected = 0;
        for exponent in 1..=9 {
            for sign in [-1.0, 1.0] {
                let tilt = sign * 10.0_f64.powi(-exponent);
                let mut pes = Transfer::new(tilt);
                // The temperatures take even and odd numbers of time steps.
                let kelvin = 170.0 + 13.0 * f64::from(exponent);
                let half = Some(QuarterSymmetry::HalfPeriod);
                let (half, _) = transfer(&mut pes, HYDROGEN, kelvin, half)?;
                let (rate, _) = transfer(&mut pes, HYDROGEN, kelvin, None)?;
                let miss = (rate.log_kappa - half.log_kappa).abs();
                let rest = rate.det_bar + half.det_bar + ERROR_SHARE * 5.0e-5;
                assert!(miss <= rest, "tilt {tilt:e}: {miss:.2e} beside {rest:.2e}");
                reflected += u32::from(rate.symmetry_bar > 0.0);
            }
        }
        assert!((2..18).contains(&reflected), "{reflected}");
        Ok(())
    }

    /// A draw can also make the bar too wide, and then the rate is refused.
    #[test]
    fn noise_of_the_hessians_leaves_no_error_beyond_the_bar() -> Result<(), SiError> {
        for noise in [1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6] {
            let mut compared = 0;
            for seed in 1..=10 {
                let mut pes = Transfer {
                    noise,
                    seed,
                    ..Transfer::new(0.0)
                };
                let mut rate = |symmetry| match transfer(&mut pes, HYDROGEN, 200.0, symmetry) {
                    Err(SiError::Runtime(reason))
                        if reason.contains("exceeds certification bar") =>
                    {
                        Ok(None)
                    }
                    found => found.map(|(rate, _)| Some(rate)),
                };
                let half = rate(Some(QuarterSymmetry::HalfPeriod))?;
                if let (Some(half), Some(rate)) = (half, rate(None)?) {
                    assert!(agree(&rate, &half), "noise {noise:e}, seed {seed}");
                    compared += 1;
                }
            }
            assert!(compared >= 8, "noise {noise:e}: {compared}");
        }
        Ok(())
    }
}
