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
use crate::units::{ANGSTROM_TO_BOHR, EV_TO_HARTREE};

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
/// `lattice_vectors` of the metadata win over the lengths and angles.
pub fn con_cell(header: &FrameHeader) -> Result<[f64; 9], SiError> {
    match header.lattice_vectors() {
        Some(vectors) => Ok(rows(vectors)),
        None => box_cell(header.boxl, header.angles),
    }
}

fn rows([a, b, c]: [[f64; 3]; 3]) -> [f64; 9] {
    [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]
}

/// Lattice vectors in the rows of the lengths in angstrom and the angles in
/// degrees of a CON file. Right angles give exact zeros off the diagonal, which
/// engines test for, and take a length of zero: such an axis does not repeat. A
/// negative length is refused.
pub fn box_cell(lengths: [f64; 3], angles: [f64; 3]) -> Result<[f64; 9], SiError> {
    let [a, b, c] = lengths;
    let refused = || {
        SiError::value(format!(
            "the CON lengths {a}, {b}, {c} and angles {}, {}, {} degrees do not make a cell",
            angles[0], angles[1], angles[2]
        ))
    };
    if !lengths
        .iter()
        .all(|length| *length >= 0.0 && length.is_finite())
    {
        return Err(refused());
    }
    // `0 0 0` stands for angles that were not given.
    if angles == [0.0; 3] || angles.iter().all(|angle| (angle - 90.0).abs() < 1e-9) {
        return Ok([a, 0.0, 0.0, 0.0, b, 0.0, 0.0, 0.0, c]);
    }
    let cell = angles
        .iter()
        .all(|angle| *angle > 0.0 && *angle < 180.0)
        .then(|| Cell::from_con_box_exact(lengths, angles).ok())
        .flatten()
        .ok_or_else(refused)?;
    Ok(rows([cell.a(), cell.b(), cell.c()]))
}

/// Whether a lattice vector of a cell has a length.
pub(crate) fn has_length(cell: &[f64; 9], axis: usize) -> bool {
    cell[3 * axis..3 * axis + 3] != [0.0; 3]
}

/// Axes along which the [`con_cell`] of a CON header repeats. Without `pbc`
/// metadata these are all that have a length.
pub(crate) fn con_periodic_axes(
    header: &FrameHeader,
    cell: &[f64; 9],
) -> Result<[bool; 3], SiError> {
    if header.pbc().is_none() && header.metadata.contains_key("pbc") {
        return Err(SiError::value(
            "the pbc metadata of a CON file must be three booleans, one per lattice vector",
        ));
    }
    let marked = header.pbc_effective();
    Ok(std::array::from_fn(|axis| {
        marked[axis] && has_length(cell, axis)
    }))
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

/// Faces closer together than this in Angstrom make an axis short. The nearest
/// image is enough from twice the cutoff on, and few cutoffs exceed 15.
const SHORT_AXIS: f64 = 30.0;

/// The axes of a cell in Angstrom along which a cutoff can reach over more than
/// one image. An axis of length zero does not repeat, and is left out. A cell of
/// three axes without a volume has none.
pub(crate) fn short_axes(cell: &[f64; 9]) -> [bool; 3] {
    face_distances(cell).map(|width| width.is_some_and(|width| width < SHORT_AXIS))
}

/// Distance of the two faces that each axis of a cell joins, in the unit of the
/// cell. In a skewed cell it is shorter than the axis, and no image is closer
/// than the shortest one. `None` for an axis of length zero, and for all axes of
/// a cell of three axes without a volume.
pub(crate) fn face_distances(cell: &[f64; 9]) -> [Option<f64>; 3] {
    let row = |axis: usize| [cell[3 * axis], cell[3 * axis + 1], cell[3 * axis + 2]];
    let dot = |a: usize, b: usize| -> f64 { (0..3).map(|k| row(a)[k] * row(b)[k]).sum() };
    let repeats: [bool; 3] = std::array::from_fn(|axis| dot(axis, axis) > 0.0);
    if repeats == [true; 3] {
        return match Cell::from_vectors(row(0), row(1), row(2), [0.0; 3]) {
            Ok(cell) => cell.widths().map(Some),
            Err(_) => [None; 3],
        };
    }
    std::array::from_fn(|axis| {
        // At most one other axis repeats. The width is at right angles to it.
        let along = (0..3)
            .find(|&other| other != axis && repeats[other])
            .map_or(0.0, |other| dot(axis, other).powi(2) / dot(other, other));
        repeats[axis].then(|| (dot(axis, axis) - along).max(0.0).sqrt())
    })
}

/// What a surface answers for a crystal in a cell doubled along its short axes.
pub(crate) enum DoubledCell {
    /// The same energy per cell and the same forces.
    Same,
    Differs(CellDifference),
    /// It takes no other number of atoms.
    Refused(SiError),
    /// The energy or the forces change when some atoms move by a lattice vector.
    NotPeriodic,
}

/// Energies per cell in hartree, gradients in hartree per bohr.
#[derive(Debug)]
pub(crate) struct CellDifference {
    pub axes: [bool; 3],
    pub single: f64,
    pub doubled: f64,
    /// Largest difference of a gradient component.
    pub gradient: f64,
    /// Differences of the same cell moved by a lattice vector.
    pub energy_noise: f64,
    pub gradient_noise: f64,
}

fn largest_change<'a>(new: &[f64], old: impl IntoIterator<Item = &'a f64>) -> f64 {
    (new.iter().zip(old)).fold(0.0, |most, (new, old)| most.max((new - old).abs()))
}

/// How the energy and the largest gradient component of `old` change when every
/// `step`-th atom moves by a vector of the cell. A surface that takes no atom
/// outside the cell shows no change.
fn change_when_moved(
    surface: &mut impl FnMut(&[f64], &[i32], &[f64; 9]) -> Result<(f64, Vec<f64>), SiError>,
    step: usize,
    (x, numbers, cell): (&[f64], &[i32], &[f64; 9]),
    old: (f64, &[f64]),
) -> (f64, f64) {
    let shift: [f64; 3] =
        std::array::from_fn(|k| (cell[k] + cell[3 + k] + cell[6 + k]) * ANGSTROM_TO_BOHR);
    let x: Vec<f64> = (x.iter().enumerate())
        .map(|(dof, value)| match dof / 3 % step {
            0 => value + shift[dof % 3],
            _ => *value,
        })
        .collect();
    surface(&x, numbers, cell).map_or((0.0, 0.0), |(energy, gradient)| {
        ((energy - old.0).abs(), largest_change(&gradient, old.1))
    })
}

/// Compare a crystal with itself in a cell doubled along every short axis. A
/// surface that takes only the nearest image of each atom answers differently
/// when its cutoff is longer than half the cell. `x` is in bohr and `cell` in
/// Angstrom.
pub(crate) fn doubled_cell(
    x: &[f64],
    numbers: &[i32],
    cell: &[f64; 9],
    mut surface: impl FnMut(&[f64], &[i32], &[f64; 9]) -> Result<(f64, Vec<f64>), SiError>,
) -> Result<DoubledCell, SiError> {
    let axes = short_axes(cell);
    let vector = |axis: usize, k: usize| cell[3 * axis + k] * ANGSTROM_TO_BOHR;
    let (single, gradient) = surface(x, numbers, cell)?;
    let (energy_noise, gradient_noise) =
        change_when_moved(&mut surface, 1, (x, numbers, cell), (single, &gradient));
    // Ten times the noise that the surface shows, and at least 1e-5 eV,
    // 1e-5 eV/Angstrom and the rounding of a sum in single precision.
    let floor = 1e-5 * EV_TO_HARTREE;
    let energy_level = (10.0 * energy_noise).max(floor).max(1e-6 * single.abs());
    let gradient_level = (10.0 * gradient_noise).max(floor / ANGSTROM_TO_BOHR);
    let same =
        |(energy, gradient): (f64, f64)| energy <= energy_level && gradient <= gradient_level;
    if !same(change_when_moved(
        &mut surface,
        2,
        (x, numbers, cell),
        (single, &gradient),
    )) {
        return Ok(DoubledCell::NotPeriodic);
    }

    let mut large = *cell;
    for axis in (0..3).filter(|&axis| axes[axis]) {
        large[3 * axis..3 * axis + 3]
            .iter_mut()
            .for_each(|entry| *entry *= 2.0);
    }
    let shifts: Vec<[f64; 3]> = (0..8)
        .map(|image: usize| [image & 1, image >> 1 & 1, image >> 2 & 1])
        .filter(|image| (0..3).all(|axis| axes[axis] || image[axis] == 0))
        .map(|image| {
            std::array::from_fn(|k| {
                (0..3)
                    .map(|axis| image[axis] as f64 * vector(axis, k))
                    .sum()
            })
        })
        .collect();
    // A water potential reads its hydrogens in pairs before its oxygens, so the
    // copies of a run of one element stay together.
    let mut order = Vec::with_capacity(numbers.len() * shifts.len());
    let mut first = 0;
    for run in numbers.chunk_by(|a, b| a == b) {
        for shift in &shifts {
            order.extend((first..first + run.len()).map(|atom| (atom, shift)));
        }
        first += run.len();
    }
    let positions: Vec<f64> = order
        .iter()
        .flat_map(|&(atom, shift)| (0..3).map(move |k| x[3 * atom + k] + shift[k]))
        .collect();
    let elements: Vec<i32> = order.iter().map(|&(atom, _)| numbers[atom]).collect();
    let (energy, forces) = match surface(&positions, &elements, &large) {
        Ok(answer) => answer,
        Err(error) => return Ok(DoubledCell::Refused(error)),
    };
    let doubled = energy / shifts.len() as f64;
    let difference = largest_change(
        &forces,
        (order.iter()).flat_map(|&(atom, _)| &gradient[3 * atom..3 * atom + 3]),
    );
    if same(((doubled - single).abs(), difference)) {
        return Ok(DoubledCell::Same);
    }
    // A single atom can move against its copies only. They are half the doubled
    // cell away, where a nearest image is not unique, so its force says nothing.
    if numbers.len() == 1 {
        let doubled_crystal = (&positions[..], &elements[..], &large);
        let (change, _) = change_when_moved(&mut surface, 2, doubled_crystal, (energy, &forces));
        if change / shifts.len() as f64 > energy_level {
            return Ok(DoubledCell::NotPeriodic);
        }
    }
    Ok(DoubledCell::Differs(CellDifference {
        axes,
        single,
        doubled,
        gradient: difference,
        energy_noise,
        gradient_noise,
    }))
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

/// Whether a surface repeats the atoms: its forces stay when every second atom
/// moves by the lattice vectors of the periodic `axes`. A surface that fails for
/// the moved atoms gives an error. `x` is in bohr and `cell` in Angstrom.
pub(crate) fn repeats_atoms(
    x: &[f64],
    cell: &[f64; 9],
    axes: [bool; 3],
    mut gradient: impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<bool, SiError> {
    let start = gradient(x)?;
    let mut shift = [0.0; 3];
    for row in (0..3).filter(|&row| axes[row]) {
        for (k, shift) in shift.iter_mut().enumerate() {
            *shift += cell[3 * row + k] * ANGSTROM_TO_BOHR;
        }
    }
    let mut change = |step: usize| {
        let moved: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(dof, value)| match dof / 3 % step {
                0 => value + shift[dof % 3],
                _ => *value,
            })
            .collect();
        let moved = gradient(&moved).map_err(|error| {
            SiError::value(format!(
                "system.periodic = true cannot be checked: the surface fails when atoms move by a lattice vector ({error})"
            ))
        })?;
        Ok::<_, SiError>(
            (moved.iter().zip(&start))
                .fold(0.0_f64, |most, (new, old)| most.max((new - old).abs())),
        )
    };
    // In eV/A. Forces that change by more than the second number when all atoms
    // move by a lattice vector are not noisy: something outside is not repeated.
    let [floor, ceiling] = [1e-5, 1e-2].map(|force| force * EV_TO_HARTREE / ANGSTROM_TO_BOHR);
    // One atom is every atom: its change cannot tell noise from a missing image.
    let noise = if x.len() > 3 { change(1)? } else { 0.0 };
    Ok(change(2)? <= (10.0 * noise).clamp(floor, ceiling))
}

/// What a surface does when all atoms move together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Translation {
    /// Nothing changes.
    Free,
    /// The forces change like those of a real vibration.
    Held,
    /// The forces change little: a weak hold, or the noise of the surface.
    Unclear,
}

/// Move all atoms by one vector and compare the change of the gradient with
/// the change when neighbours in the list move against each other. `x` is in
/// bohr. The vector points along no axis or diagonal of a usual cell. `softest`
/// is the force constant, in hartree/bohr^2, below which a hold of the whole
/// system does not count.
pub(crate) fn translation(
    x: &[f64],
    softest: f64,
    mut gradient: impl FnMut(&[f64]) -> Result<Vec<f64>, SiError>,
) -> Result<Translation, SiError> {
    const STEP: [f64; 3] = [0.171, 0.113, 0.067];
    let start = gradient(x)?;
    let mut change = |against: bool| -> Result<f64, SiError> {
        let moved: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(dof, value)| {
                let back = against && (dof / 3) % 2 == 1;
                value + if back { -STEP[dof % 3] } else { STEP[dof % 3] }
            })
            .collect();
        Ok(gradient(&moved)?
            .iter()
            .zip(&start)
            .map(|(new, old)| (new - old).powi(2))
            .sum::<f64>()
            .sqrt())
    };
    let together = change(false)?;
    let against = if x.len() > 3 { change(true)? } else { 0.0 };
    let length = STEP.iter().map(|step| step * step).sum::<f64>().sqrt();
    let atoms = (x.len() / 3) as f64;
    // The rounding of an ordinary surface is below 1e-9 hartree/bohr. A barrier
    // for the lowest temperatures can be softer than that.
    let rounding = 8.0 * f64::EPSILON * start.iter().map(|v| v * v).sum::<f64>().sqrt();
    let least = 1e-9_f64.min((softest * length / atoms.sqrt()).max(rounding));
    Ok(if together <= (1e-6 * against).max(least) {
        Translation::Free
    } else if together > 1e-2 * against {
        Translation::Held
    } else {
        Translation::Unclear
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gradient of a spring between two atoms and one from the first to a point.
    fn pair(x: &[f64], spring: f64, hold: f64) -> Result<Vec<f64>, SiError> {
        let mut gradient = vec![0.0; 6];
        for axis in 0..3 {
            let pull = spring * (x[3 + axis] - x[axis]);
            gradient[axis] = hold * x[axis] - pull;
            gradient[3 + axis] = pull;
        }
        Ok(gradient)
    }

    #[test]
    fn a_held_system_is_told_from_a_free_one() {
        let x = [0.3, 0.1, -0.2, 1.4, 2.0, 0.7];
        let of = |spring: f64, hold: f64| translation(&x, 1.0, |x| pair(x, spring, hold));
        assert_eq!(of(0.4, 0.0).expect("free"), Translation::Free);
        assert_eq!(of(0.4, 0.3).expect("held"), Translation::Held);
        assert_eq!(of(0.4, 1e-3).expect("weak"), Translation::Unclear);
        let atom = |hold: f64, softest: f64| {
            let gradient = |x: &[f64]| Ok(x.iter().map(|v| hold * v).collect());
            translation(&x[..3], softest, gradient).expect("atom")
        };
        assert_eq!(atom(0.0, 1.0), Translation::Free);
        assert_eq!(atom(1e-3, 1.0), Translation::Held);
        // Hydrogen on a barrier with a crossover at 0.02 K.
        assert_eq!(atom(2.9e-10, 1.0), Translation::Free);
        assert_eq!(atom(2.9e-10, 2.9e-13), Translation::Held);
        assert_eq!(atom(0.0, 2.9e-13), Translation::Free);
        // The last digit of a force that is the same everywhere.
        let mut calls = 0;
        let constant = |_: &[f64]| {
            calls += 1;
            Ok(vec![
                0.1 * (1.0 + f64::EPSILON * f64::from(calls)),
                0.0,
                0.0,
            ])
        };
        assert_eq!(
            translation(&x[..3], 1e-30, constant).expect("atom"),
            Translation::Free
        );
        assert!(translation(&x, 1.0, |_| Err(SiError::runtime("no"))).is_err());
    }
}
