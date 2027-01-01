//! How wide the bends of a straight molecule are.
//!
//! A harmonic bend has its angle `theta` on a plane, with the integral `2 pi k_B T / k` over
//! `exp(-k theta^2 / (2 k_B T))`. A direction in space has the sphere and not a plane, with the
//! area `4 pi`. So the harmonic bend is wider than all directions together from `k = k_B T / 2`
//! on, and for a flat bend it grows without a limit. The second derivatives do not show what holds
//! such a bend, so there is no rate.
//!
//! The angles belong to fixed lengths of the bonds. Then the force along a bond, which the two
//! states have at a crossing point, gives no curvature for a turn of the whole molecule.

use rgsafemath_core::{exact_dot_f64, exact_sum_f64};

use super::near_line::axis_of;
use crate::error::SiError;
use crate::linalg;

/// Force constant of a bend over `k_B T` below which it is wider than the sphere.
const SPHERE: f64 = 0.5;
/// The same below which the harmonic bend is only approximate. It is 40 degrees wide there.
const WIDE: f64 = 4.0;
/// Force constant in hartree that is none. It is below that of the sphere from 0.07 K on.
const FLAT: f64 = 1e-7;

/// Second derivatives of the energy of a straight molecule in the angles at its inner atoms.
#[derive(Clone, Debug)]
pub(super) struct AngleForces {
    /// The atoms from one end of the line to the other.
    order: Vec<usize>,
    /// Row-major, in hartree per square radian.
    matrix: Vec<f64>,
}

/// The softest bend of a straight molecule.
#[derive(Clone, Copy, Debug)]
pub(super) struct Bend {
    /// The angle that changes most, with its inner atom in the middle.
    atoms: [usize; 3],
    /// Force constant over `k_B T`, or in hartree from [`AngleForces::softest`] without a time.
    stiffness: f64,
}

impl AngleForces {
    /// Of the straight geometry `x` with its Cartesian derivatives. `None` for two atoms.
    pub fn new(x: &[f64], gradient: &[f64], hessian: &[f64]) -> Result<Option<Self>, SiError> {
        let atoms = x.len() / 3;
        if atoms < 3 {
            return Ok(None);
        }
        let axis = axis_of(x)?;
        let along = |v: &[f64], atom: usize| exact_dot_f64(&v[3 * atom..3 * atom + 3], &axis);
        let mut order: Vec<usize> = (0..atoms).collect();
        order.sort_by(|&i, &j| along(x, i).total_cmp(&along(x, j)));
        let place: Vec<f64> = order.iter().map(|&atom| along(x, atom)).collect();
        // Mean of the two directions off the line.
        let across = |i: usize, j: usize| {
            let (row, column) = (3 * order[i], 3 * order[j]);
            let parts = (0..9).map(|k| {
                let (a, b) = (k / 3, k % 3);
                let off = f64::from(u8::from(a == b)) - axis[a] * axis[b];
                0.5 * off * hessian[(row + a) * x.len() + column + b]
            });
            exact_sum_f64(&parts.collect::<Vec<_>>())
        };
        // An angle at an inner atom moves all atoms behind it, and each bond behind it gets
        // shorter along the line.
        let step = |angle: usize, atom: usize| (place[atom] - place[angle + 1]).max(0.0);
        let slopes: Vec<f64> = order.iter().map(|&atom| along(gradient, atom)).collect();
        let pull =
            |bond: usize| exact_sum_f64(&slopes[bond + 1..]) * (place[bond + 1] - place[bond]);
        let inner = atoms - 2;
        let mut matrix = Vec::with_capacity(inner * inner);
        for k in 0..inner {
            for l in 0..inner {
                let mut parts: Vec<f64> = (0..atoms * atoms)
                    .map(|pair| {
                        let (i, j) = (pair / atoms, pair % atoms);
                        step(k, i) * across(i, j) * step(l, j)
                    })
                    .collect();
                parts.extend((k.max(l) + 1..atoms - 1).map(|bond| -pull(bond)));
                matrix.push(exact_sum_f64(&parts));
            }
        }
        Ok(Some(Self { order, matrix }))
    }

    /// The softest bend with these surfaces, each for its time.
    pub fn softest(surfaces: &[Self], times: &[f64]) -> Result<Option<Bend>, SiError> {
        let Some(first) = surfaces.first() else {
            return Ok(None);
        };
        let n = first.order.len() - 2;
        let sum: Vec<f64> = (0..n * n)
            .map(|k| {
                let own: Vec<f64> = surfaces.iter().map(|surface| surface.matrix[k]).collect();
                exact_dot_f64(&own, times)
            })
            .collect();
        let symmetric: Vec<f64> = (0..n * n)
            .map(|k| 0.5 * (sum[k] + sum[(k % n) * n + k / n]))
            .collect();
        let (stiffness, bends) = linalg::eigh(&symmetric, n)?;
        let most = (0..n)
            .max_by(|&i, &j| bends[i * n].abs().total_cmp(&bends[j * n].abs()))
            .unwrap_or_default();
        Ok(Some(Bend {
            atoms: [0, 1, 2].map(|k| first.order[most + k]),
            stiffness: stiffness[0],
        }))
    }

    /// Refuses the minimum of a reactant with a bend that has no curvature at all, in place of its
    /// vibrations, which have no value then.
    pub fn require_curved(&self, elements: &[String]) -> Result<(), SiError> {
        match Self::softest(std::slice::from_ref(self), &[1.0])? {
            Some(bend) if bend.stiffness.abs() < FLAT => Err(SiError::value(format!(
                "the minimum of the reactant is straight and its bend {} is flat: the force \
                 constant is {:.1e} hartree per square radian, so at every temperature the \
                 harmonic bend is wider than the sphere of all its directions. {UNKNOWN}",
                bend.name(elements),
                bend.stiffness
            ))),
            _ => Ok(()),
        }
    }
}

const UNKNOWN: &str = "The second derivatives do not show how far such a bend goes, so there is \
                       no rate";

impl Bend {
    /// Force constant over `k_B T`, or in hartree without a time.
    pub fn stiffness(&self) -> f64 {
        self.stiffness
    }

    /// Whether the bend leaves the error of a rate open.
    pub fn is_wide(&self) -> bool {
        !(self.stiffness >= WIDE)
    }

    /// Refuses a bend that is wider than the sphere at the reactant (0) or the crossing (1).
    pub fn require(&self, place: usize, elements: &[String]) -> Result<(), SiError> {
        if self.stiffness >= SPHERE {
            return Ok(());
        }
        Err(SiError::value(format!(
            "the {} is straight and its bend {} is flat: the force constant is {:.1e} k_B T per \
             square radian at this temperature, and below {SPHERE} the harmonic bend is wider than \
             the sphere of all its directions. {UNKNOWN}",
            PLACES[place],
            self.name(elements),
            self.stiffness
        )))
    }

    pub fn warning(&self, place: usize, elements: &[String]) -> String {
        format!(
            "the {} is straight and its harmonic bend {} is {:.0} degrees wide. The second \
             derivatives do not show how far such a bend goes, so the error of the rate is not known",
            PLACES[place],
            self.name(elements),
            (2.0 / self.stiffness).sqrt().to_degrees()
        )
    }

    fn name(&self, elements: &[String]) -> String {
        self.atoms.map(|atom| elements[atom].as_str()).join("-")
    }
}

const PLACES: [&str; 2] = ["minimum of the reactant", "crossing point"];

#[cfg(test)]
mod tests {
    use super::*;

    /// Bonds with springs and forces, and a bend at each inner atom in closed form.
    fn chain(x: &[f64], bonds: &[[f64; 3]], bends: &[f64]) -> f64 {
        let side = |k: usize| [0, 1, 2].map(|i| x[3 * k + 3 + i] - x[3 * k + i]);
        let length = |v: &[f64; 3]| exact_dot_f64(v, v).sqrt();
        let stretch = |(k, [at, slope, spring]): (usize, &[f64; 3])| {
            let far = length(&side(k)) - at;
            far * (slope + 0.5 * spring * far)
        };
        let bend = |(k, force): (usize, &f64)| {
            let (a, b) = (side(k), side(k + 1));
            force * (1.0 - exact_dot_f64(&a, &b) / (length(&a) * length(&b)))
        };
        bonds.iter().enumerate().map(stretch).sum::<f64>()
            + bends.iter().enumerate().map(bend).sum::<f64>()
    }

    fn forces(x: &[f64], energy: &dyn Fn(&[f64]) -> f64) -> AngleForces {
        let (n, h) = (x.len(), 1e-3);
        let at = |steps: [(usize, f64); 2]| {
            let mut y = x.to_vec();
            steps.iter().for_each(|(i, step)| y[*i] += step);
            energy(&y)
        };
        let gradient: Vec<f64> = (0..n)
            .map(|i| (at([(i, h), (i, 0.0)]) - at([(i, -h), (i, 0.0)])) / (2.0 * h))
            .collect();
        let hessian: Vec<f64> = (0..n * n)
            .map(|k| {
                let of = |a: f64, b: f64| at([(k / n, a * h), (k % n, b * h)]);
                (of(1.0, 1.0) - of(1.0, -1.0) - of(-1.0, 1.0) + of(-1.0, -1.0)) / (4.0 * h * h)
            })
            .collect();
        AngleForces::new(x, &gradient, &hessian).unwrap().unwrap()
    }

    /// The force constants of the angles come back, also with a force along the bonds and with
    /// the atoms in another order than along the line.
    #[test]
    fn the_force_constants_are_those_of_the_angles() {
        let bonds = [[2.0, 0.03, 0.4], [2.2, -0.05, 0.5], [1.9, 0.02, 0.3]];
        let bends = [0.02, 0.005];
        let line = [0.0, 2.1, 4.1, 6.3];
        let x: Vec<f64> = line
            .iter()
            .flat_map(|z| [0.48 * z, 0.6 * z, 0.64 * z])
            .collect();
        let found = forces(&x, &|x| chain(x, &bonds, &bends));
        for (own, expected) in found.matrix.iter().zip([bends[0], 0.0, 0.0, bends[1]]) {
            assert!((own - expected).abs() < 1e-6, "{own} {expected}");
        }
        let elements = ["H", "C", "N", "O"].map(String::from);
        let bend = AngleForces::softest(&[found.clone()], &[1.0])
            .unwrap()
            .unwrap();
        assert!((bend.stiffness / bends[1] - 1.0).abs() < 1e-3);
        assert!(["C-N-O", "O-N-C"].contains(&&bend.name(&elements)[..]));

        let traded = |x: &[f64]| -> Vec<f64> { [&x[6..9], &x[..3], &x[9..], &x[3..6]].concat() };
        let back = |x: &[f64]| -> Vec<f64> { [&x[3..6], &x[9..], &x[..3], &x[6..9]].concat() };
        let other = forces(&traded(&x), &|x| chain(&back(x), &bonds, &bends));
        let bend = AngleForces::softest(&[other], &[1.0]).unwrap().unwrap();
        assert!((bend.stiffness / bends[1] - 1.0).abs() < 1e-3);
    }

    /// The two states of a crossing count by their times.
    #[test]
    fn a_bend_of_two_states_has_the_time_on_each() {
        let state = |stiffness: f64| AngleForces {
            order: vec![2, 0, 1],
            matrix: vec![stiffness],
        };
        let both = [state(0.06), state(-0.02)];
        let elements = ["C", "O", "H"].map(String::from);
        let at = |times: [f64; 2]| AngleForces::softest(&both, &times).unwrap().unwrap();
        assert!((at([100.0, 50.0]).stiffness - 5.0).abs() < 1e-12);
        assert!(!at([100.0, 50.0]).is_wide());
        let wide = at([100.0, 200.0]);
        assert!(wide.is_wide() && wide.require(1, &elements).is_ok());
        assert!(wide
            .warning(1, &elements)
            .contains("bend H-C-O is 57 degrees wide"));
        let refused = at([100.0, 280.0]).require(1, &elements).unwrap_err();
        assert!(refused
            .to_string()
            .contains("crossing point is straight and its bend H-C-O"));
    }

    /// The limit is where the harmonic bend has the integral of the sphere.
    #[test]
    fn a_bend_is_flat_where_it_is_wider_than_the_sphere() {
        use std::f64::consts::PI;
        assert_eq!(2.0 * PI / SPHERE, 4.0 * PI);
        assert!((f64::sqrt(2.0 / WIDE).to_degrees() - 40.5).abs() < 0.1);
        let elements = ["O", "C", "S"].map(String::from);
        let of = |stiffness: f64| Bend {
            atoms: [0, 1, 2],
            stiffness,
        };
        for flat in [0.499, 1e-4, 0.0, -1.0, f64::NAN] {
            assert!(of(flat).require(0, &elements).is_err(), "{flat}");
        }
        assert!(of(0.501).require(0, &elements).is_ok() && of(0.501).is_wide());
        assert!(!of(4.0).is_wide());
    }
}
