//! Periodic deltas for a surface.
//!
//! A Cartesian difference on the PES or Hessian path is [`displacement`]: the
//! nearest image of `q - p` by [`Cell::displacement_euclidean`]. The stored
//! origin does not enter it. The wrap in fractional coordinates,
//! [`Cell::displacement`], is the same in a rectangular cell but misses the
//! nearest image of a long difference in a skewed one.
//!
//! Neighbour rows come from [`linkcell::pairs_within`]. The row already
//! carries the image `S`. The distance is [`Cell::dist2_shifted`] with
//! [`Cell::lattice_shift`] of that `S`, once. The shifted delta is not
//! wrapped again.

use linkcell::pairs_within;
use minimage::Cell;
use readcon_core::types::{lengths_and_angles, FrameHeader};

use crate::error::SiError;

/// `reduce_tilts` of a cell with `a` along x and `b` in the xy plane, the
/// LAMMPS / eOn / HOOMD / GROMACS frame. A cell in another orientation is
/// returned as it is. Turning it into that frame would leave the coordinates
/// behind, and `linkcell` and the nearest image take any orientation.
pub fn prepare_cell(cell: Cell) -> Result<Cell, SiError> {
    if !cell.is_restricted() {
        return Ok(cell);
    }
    cell.reduce_tilts()
        .map_err(|e| SiError::runtime(format!("reduce_tilts: {e}")))
}

/// Lattice vectors of a CON header in the rows, in angstrom. The
/// `lattice_vectors` of the metadata win over the lengths and angles. Right
/// angles give exact zeros off the diagonal, which engines test for.
pub fn con_cell(header: &FrameHeader) -> Result<[f64; 9], SiError> {
    let rows = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]
    };
    if let Some([a, b, c]) = header.lattice_vectors() {
        return Ok(rows(a, b, c));
    }
    let [a, b, c] = header.boxl;
    let angles = header.angles;
    // `0 0 0` stands for angles that were not given.
    if angles == [0.0; 3] || angles.iter().all(|angle| (angle - 90.0).abs() < 1e-9) {
        return Ok([a, 0.0, 0.0, 0.0, b, 0.0, 0.0, 0.0, c]);
    }
    let cell = angles
        .iter()
        .all(|angle| *angle > 0.0 && *angle < 180.0)
        .then(|| Cell::from_con_box_exact(header.boxl, angles).ok())
        .flatten()
        .ok_or_else(|| {
            SiError::value(format!(
                "the CON lengths {a}, {b}, {c} and angles {}, {}, {} degrees do not make a cell",
                angles[0], angles[1], angles[2]
            ))
        })?;
    Ok(rows(cell.a(), cell.b(), cell.c()))
}

/// Lengths and angles of a CON header, for code that carries the cell in that
/// form. It puts `a` along x and `b` in the xy plane, so `lattice_vectors` in
/// another orientation are refused: the coordinates would not belong to it.
pub fn con_box(header: &FrameHeader) -> Result<([f64; 3], [f64; 3]), SiError> {
    let Some(vectors) = header.lattice_vectors() else {
        return Ok((header.boxl, header.angles));
    };
    let (lengths, angles) = lengths_and_angles(vectors);
    let cell = Cell::from_con_box_exact(lengths, angles)
        .map_err(|e| SiError::value(format!("CON lattice_vectors {vectors:?}: {e}")))?;
    let scale = lengths.iter().copied().fold(0.0, f64::max);
    let mut entries = cell.h().into_iter().flatten().zip(vectors.iter().flatten());
    if entries.any(|(new, old)| (new - old).abs() > 1e-6 * scale) {
        return Err(SiError::value(format!(
            "CON lattice_vectors {vectors:?} must have a along x and b in the xy plane"
        )));
    }
    Ok((lengths, angles))
}

/// One linkcell row and the single shifted distance.
#[derive(Clone, Copy, Debug)]
pub struct ShiftedPair {
    pub i: usize,
    pub j: usize,
    pub shift: [i32; 3],
    /// `|q + lattice_shift(S) - p|^2`. Not a second wrap.
    pub dist2: f64,
}

/// Cutoff pairs. `dist2` is `dist2_shifted` of the stencil the row carries.
pub fn shifted_pairs(
    cell: &Cell,
    xyz: &[[f64; 3]],
    cutoff: f64,
) -> Result<Vec<ShiftedPair>, SiError> {
    let rows = pairs_within(xyz, cell, cutoff, None, None, true)
        .map_err(|e| SiError::runtime(format!("pairs_within: {e}")))?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let shift = cell.lattice_shift(row.shift[0], row.shift[1], row.shift[2]);
        let dist2 = cell.dist2_shifted(xyz[row.i], xyz[row.j], shift);
        out.push(ShiftedPair {
            i: row.i,
            j: row.j,
            shift: row.shift,
            dist2,
        });
    }
    Ok(out)
}

/// Nearest-image `q - p` for one atom pair. Origin is not added.
pub fn displacement(cell: &Cell, p: [f64; 3], q: [f64; 3]) -> [f64; 3] {
    cell.displacement_euclidean(p, q)
}

/// Columns of one `pairs_within` update. `shift` is the integer image
/// the row carried. The vector is `q + H S - p` from that image, once.
#[derive(Clone, Debug)]
pub struct PairColumns {
    pub i: Vec<u32>,
    pub j: Vec<u32>,
    pub shift: Vec<[i32; 3]>,
    pub dist2: Vec<f64>,
}

impl PairColumns {
    pub fn len(&self) -> usize {
        self.i.len()
    }

    pub fn is_empty(&self) -> bool {
        self.i.is_empty()
    }
}

/// Verlet list on `linkcell`. The candidate cutoff is `cutoff + skin`.
/// A rebuild is due when an atom has moved more than half the skin.
///
/// `update` keeps the shift from [`pairs_within`] and measures
/// [`Cell::dist2_shifted`] once. Those vectors are not passed through
/// [`displacement`].
pub struct VerletSkin {
    cell: Cell,
    cutoff: f64,
    skin: f64,
    reference: Vec<[f64; 3]>,
    built: bool,
}

impl VerletSkin {
    pub fn new(cell: Cell, cutoff: f64, skin: f64) -> Result<Self, SiError> {
        let cell = prepare_cell(cell)?;
        if !(cutoff.is_finite() && cutoff > 0.0 && skin.is_finite() && skin >= 0.0) {
            return Err(SiError::value(
                "skin cutoff must be positive and the skin finite",
            ));
        }
        Ok(Self {
            cell,
            cutoff,
            skin,
            reference: Vec::new(),
            built: false,
        })
    }

    pub fn needs_rebuild(&self, xyz: &[[f64; 3]]) -> bool {
        if !self.built || self.reference.len() != xyz.len() {
            return true;
        }
        let limit = 0.5 * self.skin;
        let limit2 = limit * limit;
        self.reference.iter().zip(xyz).any(|(was, now)| {
            let dx = now[0] - was[0];
            let dy = now[1] - was[1];
            let dz = now[2] - was[2];
            dx * dx + dy * dy + dz * dz > limit2
        })
    }

    /// Pairs inside the cutoff and the single shifted vectors from this update.
    pub fn update(&mut self, xyz: &[[f64; 3]]) -> Result<(PairColumns, Vec<[f64; 3]>), SiError> {
        let reach = self.cutoff + self.skin;
        let rows = pairs_within(xyz, &self.cell, reach, None, None, true)
            .map_err(|e| SiError::runtime(format!("pairs_within: {e}")))?;
        let cut2 = self.cutoff * self.cutoff;
        let mut cols = PairColumns {
            i: Vec::new(),
            j: Vec::new(),
            shift: Vec::new(),
            dist2: Vec::new(),
        };
        let mut vectors = Vec::new();
        for row in rows {
            let shift = self
                .cell
                .lattice_shift(row.shift[0], row.shift[1], row.shift[2]);
            let dist2 = self.cell.dist2_shifted(xyz[row.i], xyz[row.j], shift);
            if dist2 >= cut2 {
                continue;
            }
            let q = xyz[row.j];
            let p = xyz[row.i];
            vectors.push([
                q[0] + shift[0] - p[0],
                q[1] + shift[1] - p[1],
                q[2] + shift[2] - p[2],
            ]);
            cols.i.push(row.i as u32);
            cols.j.push(row.j as u32);
            cols.shift.push(row.shift);
            cols.dist2.push(dist2);
        }
        self.reference = xyz.to_vec();
        self.built = true;
        Ok((cols, vectors))
    }

    pub fn cell(&self) -> &Cell {
        &self.cell
    }
}

/// Neighbour pairs of one ring, built on the bead centroid.
///
/// The instanton springs are not pairs in this list. They stay in the
/// Galerkin residual. `skin` is accepted so a later rebuild can use the
/// same Verlet rule; the list itself is one `pairs_within` of the centroid.
pub struct RingNeighbours {
    beads: usize,
    atoms: usize,
    pairs: Vec<(usize, usize)>,
}

impl RingNeighbours {
    pub fn beads(&self) -> usize {
        self.beads
    }

    pub fn atoms(&self) -> usize {
        self.atoms
    }

    pub fn sparsity(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pairs.iter().copied()
    }
}

/// One neighbour list for every bead, built on the ring centroid.
pub fn ring_neighbours(
    xyz: &[[f64; 3]],
    beads: usize,
    cell: Cell,
    cutoff: f64,
    _skin: f64,
) -> Result<RingNeighbours, SiError> {
    if beads == 0 || xyz.len() % beads != 0 {
        return Err(SiError::value("ring beads do not divide the coordinates"));
    }
    let cell = prepare_cell(cell)?;
    let atoms = xyz.len() / beads;
    let mut centroid = vec![[0.0; 3]; atoms];
    for bead in 0..beads {
        for atom in 0..atoms {
            let p = xyz[bead * atoms + atom];
            for k in 0..3 {
                centroid[atom][k] += p[k];
            }
        }
    }
    let scale = beads as f64;
    for point in &mut centroid {
        for k in 0..3 {
            point[k] /= scale;
        }
    }
    let rows = pairs_within(&centroid, &cell, cutoff, None, None, true)
        .map_err(|e| SiError::runtime(format!("pairs_within: {e}")))?;
    let pairs = rows
        .into_iter()
        .filter(|row| row.i != row.j)
        .map(|row| (row.i, row.j))
        .collect();
    Ok(RingNeighbours {
        beads,
        atoms,
        pairs,
    })
}
