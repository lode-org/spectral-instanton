//! Turning-point observable `x = d(NH) - d(OH)`.
//!
//! The caller supplies the atom indices and the cell, of any
//! shape, or `None` without periodic images. This module
//! does not invent indices for a 254-atom geometry.

use minimage::Cell;

#[derive(Clone, Copy, Debug)]
pub struct BondPair {
    pub donor: usize,
    pub hydrogen: usize,
}

/// `d(second) - d(first)` on one geometry, nearest image.
pub fn bond_difference(
    cell: Option<&Cell>,
    coords: &[f64],
    first: BondPair,
    second: BondPair,
) -> f64 {
    let p = |atom: usize| [coords[3 * atom], coords[3 * atom + 1], coords[3 * atom + 2]];
    let distance = |a: [f64; 3], b: [f64; 3]| match cell {
        Some(cell) => cell.dist2_euclidean(a, b).sqrt(),
        None => rgsafemath_core::hypot_certified(
            rgsafemath_core::hypot_certified(b[0] - a[0], b[1] - a[1]),
            b[2] - a[2],
        ),
    };
    distance(p(second.donor), p(second.hydrogen)) - distance(p(first.donor), p(first.hydrogen))
}

/// Value of `d(NH) - d(OH)` on the bead nearest a turning point.
///
/// The turning bead is the one with the largest kinetic step, which sits near
/// a classical turning point of a single barrier crossing. The caller passes
/// `oh` and `nh`.
pub fn turning_observable(
    cell: Option<&Cell>,
    beads: &[f64],
    n_atom: usize,
    oh: BondPair,
    nh: BondPair,
) -> f64 {
    let n = n_atom * 3;
    let p = beads.len() / n;
    let mut best = 0;
    let mut best_step = -1.0;
    for bead in 0..p {
        let nxt = (bead + 1) % p;
        let mut step = 0.0;
        for a in 0..n {
            let d = beads[nxt * n + a] - beads[bead * n + a];
            step += d * d;
        }
        if step > best_step {
            best_step = step;
            best = bead;
        }
    }
    bond_difference(cell, &beads[best * n..(best + 1) * n], oh, nh)
}
