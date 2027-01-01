//! Persistent DFT PES adapter (GPAW over Unix socket via `RgpotGate`),
//! generic minimum-image crystal unwrapping via `minimage`, heuristic
//! Hessian-free active curvature probing via `gpr_model_posterior_covariance_batch_checked`
//! (ABI 1.27) and `Pes::directional`, and bordered Hill verification.

use std::collections::HashMap;
#[cfg(feature = "gpridge")]
use std::collections::HashSet;
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use minimage::Cell;

use crate::counter::CallCounter;
use crate::error::SiError;
use crate::forcegate::RgpotGate;
#[cfg(feature = "gpridge")]
use crate::galerkin::reorthogonalize;
#[cfg(feature = "gpridge")]
use crate::gpridge::{GpAtomsSpec, GpCurvaturePes};
#[cfg(feature = "gpridge")]
use crate::hill::action_tolerance;
use crate::hill::{hill_log_ratio_on_orbit, logdet_tolerance, translation_level, HillOrbit, HillRatio};
use crate::outward::add_up;
#[cfg(feature = "gpridge")]
use crate::index::vibrational_spectrum;
#[cfg(feature = "gpridge")]
use crate::linalg;
use crate::orbit_response::{orbit_response, HillSamples, OrbitResponse};
#[cfg(feature = "gpridge")]
use crate::orbit_response::{curvature_weights, nodes_for_weights, period_mean};
use crate::pbc::{displacement, prepare_cell};
#[cfg(feature = "gpridge")]
use crate::pes::Phase;
use crate::pes::{Pes, PesDeriv};
use crate::spectral::{fluctuation_samples, log_two_sinh};

pub const BOHR_PER_ANGSTROM: f64 = crate::units::ANGSTROM_TO_BOHR;
pub const HARTREE_PER_EV: f64 = crate::units::EV_TO_HARTREE;
pub const AMU_TO_AU: f64 = 1822.8885;
pub const AU_TIME_S: f64 = 2.4188843265857e-17;
const DFT_SOCKET_WAIT: Duration = Duration::from_secs(300);

/// Largest DFT worker response line, in bytes, including the trailing newline.
///
/// One response is a single JSON object: energy, one force component per
/// Cartesian coordinate, and a wall time. 8 MiB is past a crystal of ordinary
/// size. A longer line is [`SiError::DftResponseTooLong`] and is not parsed.
const DFT_WORKER_LINE_MAX: usize = 8 * 1024 * 1024;

/// Consecutive nonnegative eigenvalues at least this many times apart are
/// different scales. The cluster below that gap is the near-zero set.
/// `1e-8` against a mode of `1` is inside it. A smooth ladder is not.
const RIGID_EIGENVALUE_GAP: f64 = 1.0e3;

/// Probe displacement in Bohr.
///
/// `kappa = 2 E / L²` is the curvature of a parabola of height `barrier_ha`
/// across a hop `hop_bohr`. `gradient_noise * hop_bohr / kappa` is a length
/// squared: force times length, divided by curvature. The displacement is
/// the square root of that length squared.
pub fn probe_displacement_bohr(
    gradient_noise: f64,
    hop_bohr: f64,
    barrier_ha: f64,
) -> Result<f64, SiError> {
    if !(gradient_noise.is_finite() && gradient_noise >= 0.0)
        || !(hop_bohr.is_finite() && hop_bohr > 0.0)
        || !(barrier_ha.is_finite() && barrier_ha > 0.0)
    {
        return Err(SiError::value(
            "probe displacement needs a finite non-negative force noise, a positive hop, and a positive barrier",
        ));
    }
    let kappa = (2.0 * barrier_ha) / (hop_bohr * hop_bohr);
    if !(kappa.is_finite() && kappa > 0.0) {
        return Err(SiError::NonFiniteCurvature);
    }
    let length_sq = gradient_noise * hop_bohr / kappa;
    let delta = length_sq.sqrt();
    if !delta.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(delta)
}

/// Diffusion prefactor $n l^2 / (2 d)$ in $\text{cm}^2$ from
/// Ásgeirsson, Arnaldsson, Jónsson, J. Chem. Phys. 148, 102334 (2018), Sec. IIIB:
/// $n = 4$ equivalent nearest Td sites, $d = 3$, $l = 1.17\ \text{\AA}$.
pub const TA_H_DIFFUSION_FACTOR_CM2: f64 = 9.13e-17;

/// Generic periodic frame descriptor supplied by the caller (e.g. `.con` files).
#[derive(Clone, Copy, Debug)]
pub struct CrystalFrame<'a> {
    pub box_a: [f64; 3],
    pub angles_deg: [f64; 3],
    pub symbols: &'a [String],
    pub fixed: &'a [bool],
    pub masses_amu: &'a [f64],
    pub atomic_nrs: &'a [i32],
    pub positions_a: &'a [f64],
}

/// Validate frame dimensions, finiteness, and cross-file identity (symbols,
/// fixed masks, atomic numbers, masses, and cell box/angles).
pub fn validate_consistent_frames(frames: &[CrystalFrame<'_>]) -> Result<(), SiError> {
    let first = frames
        .first()
        .ok_or_else(|| SiError::value("crystal frame list is empty"))?;
    let n_atoms = first.symbols.len();
    if n_atoms == 0 {
        return Err(SiError::value("crystal geometry contains no atoms"));
    }
    let check_single = |frame: &CrystalFrame<'_>, idx: usize| -> Result<(), SiError> {
        if frame.symbols.len() != n_atoms
            || frame.fixed.len() != n_atoms
            || frame.masses_amu.len() != n_atoms
            || frame.atomic_nrs.len() != n_atoms
            || frame.positions_a.len() != 3 * n_atoms
        {
            return Err(SiError::value(format!(
                "crystal frame {idx} length mismatch against reference ({n_atoms} atoms)"
            )));
        }
        if frame.box_a.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(SiError::value(format!(
                "crystal frame {idx} has invalid cell side lengths"
            )));
        }
        if frame
            .angles_deg
            .iter()
            .any(|&a| !a.is_finite() || a <= 0.0 || a >= 180.0)
        {
            return Err(SiError::value(format!(
                "crystal frame {idx} has invalid cell angles"
            )));
        }
        if frame.masses_amu.iter().any(|&m| !m.is_finite() || m <= 0.0) {
            return Err(SiError::value(format!(
                "crystal frame {idx} has non-positive or non-finite mass"
            )));
        }
        if frame.atomic_nrs.iter().any(|&z| z <= 0) {
            return Err(SiError::value(format!(
                "crystal frame {idx} has non-positive atomic number"
            )));
        }
        if frame.positions_a.iter().any(|&v| !v.is_finite()) {
            return Err(SiError::value(format!(
                "crystal frame {idx} contains non-finite coordinates"
            )));
        }
        Ok(())
    };
    check_single(first, 0)?;
    for (idx, frame) in frames.iter().enumerate().skip(1) {
        check_single(frame, idx)?;
        if frame.symbols != first.symbols {
            return Err(SiError::value(format!(
                "crystal frame {idx} symbol list differs from reference frame"
            )));
        }
        if frame.fixed != first.fixed {
            return Err(SiError::value(format!(
                "crystal frame {idx} fixed mask differs from reference frame"
            )));
        }
        if frame.atomic_nrs != first.atomic_nrs {
            return Err(SiError::value(format!(
                "crystal frame {idx} atomic numbers differ from reference frame"
            )));
        }
        for (atom, (&m, &m0)) in frame
            .masses_amu
            .iter()
            .zip(first.masses_amu.iter())
            .enumerate()
        {
            if (m - m0).abs() > 1e-12 * m0.abs() {
                return Err(SiError::value(format!(
                    "crystal frame {idx} atom {atom} mass {m} differs from reference {m0}"
                )));
            }
        }
        for axis in 0..3 {
            if (frame.box_a[axis] - first.box_a[axis]).abs() > 1e-10 * first.box_a[axis].abs() {
                return Err(SiError::value(format!(
                    "crystal frame {idx} box side {axis} differs from reference"
                )));
            }
            if (frame.angles_deg[axis] - first.angles_deg[axis]).abs()
                > 1e-10 * first.angles_deg[axis].abs()
            {
                return Err(SiError::value(format!(
                    "crystal frame {idx} cell angle {axis} differs from reference"
                )));
            }
        }
    }
    Ok(())
}

/// Periodic crystal layout with mobile DOFs ordered before fixed anchor atoms,
/// unwrapped via `minimage::Cell` around an input-derived mobile anchor atom so
/// no mobile coordinate crosses a periodic boundary during the hop.
#[derive(Clone, Debug)]
pub struct CrystalLayout {
    pub n_atoms: usize,
    pub box_a: [f64; 3],
    pub angles_deg: [f64; 3],
    pub anchor_atom: usize,
    pub symbols: Vec<String>,
    pub mobile_atoms: Vec<usize>,
    pub fixed_atoms: Vec<usize>,
    pub fixed_positions_a: Vec<f64>,
    pub gp_anchor_atoms: Vec<usize>,
    pub fixed_tail_bohr: Vec<f64>,
    pub atom_types: Vec<i32>,
    pub atomic_nrs: Vec<i32>,
    pub masses_au: Vec<f64>,
}

impl CrystalLayout {
    /// Construct a layout from `ref_frame` and companion frames (`other_frames`),
    /// validating cross-file identity and deriving species types, the unwrapping
    /// anchor atom (largest MIC displacement mobile atom, falling back to first
    /// mobile atom), and fixed-atom shells from input.
    pub fn from_frames(
        ref_frame: CrystalFrame<'_>,
        other_frames: &[CrystalFrame<'_>],
        anchor_shells: Option<usize>,
    ) -> Result<Self, SiError> {
        let mut all_frames = Vec::with_capacity(1 + other_frames.len());
        all_frames.push(ref_frame);
        all_frames.extend_from_slice(other_frames);
        validate_consistent_frames(&all_frames)?;

        let cell = prepare_cell(
            Cell::from_con_box(ref_frame.box_a, ref_frame.angles_deg)
                .map_err(|err| SiError::runtime(format!("cell from_con_box: {err}")))?,
        )?;
        let mobile_atoms: Vec<usize> = ref_frame
            .fixed
            .iter()
            .enumerate()
            .filter_map(|(idx, &is_fixed)| (!is_fixed).then_some(idx))
            .collect();
        if mobile_atoms.is_empty() {
            return Err(SiError::value("crystal geometry has no mobile atoms"));
        }

        let mut anchor_atom = mobile_atoms[0];
        let mut best_disp = -1.0_f64;
        for &atom in &mobile_atoms {
            let p_ref = [
                ref_frame.positions_a[3 * atom],
                ref_frame.positions_a[3 * atom + 1],
                ref_frame.positions_a[3 * atom + 2],
            ];
            let mut max_d2 = 0.0_f64;
            for other in other_frames {
                let p_oth = [
                    other.positions_a[3 * atom],
                    other.positions_a[3 * atom + 1],
                    other.positions_a[3 * atom + 2],
                ];
                let d = displacement(&cell, p_ref, p_oth);
                let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if d2 > max_d2 {
                    max_d2 = d2;
                }
            }
            if max_d2 > best_disp {
                best_disp = max_d2;
                anchor_atom = atom;
            }
        }

        Self::from_reference_inner(ref_frame, anchor_atom, anchor_shells)
    }

    pub fn from_reference(
        frame: CrystalFrame<'_>,
        anchor_atom: Option<usize>,
        anchor_shells: Option<usize>,
    ) -> Result<Self, SiError> {
        validate_consistent_frames(&[frame])?;
        let mobile_first = frame
            .fixed
            .iter()
            .position(|&is_fixed| !is_fixed)
            .ok_or_else(|| SiError::value("crystal geometry has no mobile atoms"))?;
        let anchor = anchor_atom.unwrap_or(mobile_first);
        if anchor >= frame.symbols.len() {
            return Err(SiError::value("anchor_atom index out of range"));
        }
        Self::from_reference_inner(frame, anchor, anchor_shells)
    }

    fn from_reference_inner(
        frame: CrystalFrame<'_>,
        anchor_atom: usize,
        anchor_shells: Option<usize>,
    ) -> Result<Self, SiError> {
        if let Some(0) = anchor_shells {
            return Err(SiError::value("anchor_shells must be >= 1 when specified"));
        }
        let n_atoms = frame.symbols.len();
        let cell_scale_a = 0.5 * frame.box_a.iter().copied().fold(f64::INFINITY, f64::min);
        let cell = prepare_cell(
            Cell::from_con_box(frame.box_a, frame.angles_deg)
                .map_err(|err| SiError::runtime(format!("cell from_con_box: {err}")))?,
        )?;
        let ref_anchor = [
            frame.positions_a[3 * anchor_atom],
            frame.positions_a[3 * anchor_atom + 1],
            frame.positions_a[3 * anchor_atom + 2],
        ];
        let mut mobile_atoms = Vec::new();
        let mut fixed_atoms = Vec::new();
        for (idx, &is_fixed) in frame.fixed.iter().enumerate() {
            if is_fixed {
                fixed_atoms.push(idx);
            } else {
                mobile_atoms.push(idx);
            }
        }
        let mut fixed_positions_a = Vec::with_capacity(3 * fixed_atoms.len());
        let mut fixed_by_dist: Vec<(f64, usize, [f64; 3])> = Vec::with_capacity(fixed_atoms.len());
        for &atom in &fixed_atoms {
            let p = [
                frame.positions_a[3 * atom],
                frame.positions_a[3 * atom + 1],
                frame.positions_a[3 * atom + 2],
            ];
            let delta = displacement(&cell, ref_anchor, p);
            let unwrapped_a = [
                ref_anchor[0] + delta[0],
                ref_anchor[1] + delta[1],
                ref_anchor[2] + delta[2],
            ];
            fixed_positions_a.extend_from_slice(&unwrapped_a);
            let dist_a = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            fixed_by_dist.push((dist_a, atom, unwrapped_a));
        }
        fixed_by_dist.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Shell grouping tolerance scales with half the shortest cell side (no fixed 1 A floor).
        // When `anchor_shells` is None, all fixed shells present in the cell are kept.
        let tol = f64::EPSILON.cbrt() * cell_scale_a;
        let mut gp_anchor_atoms = Vec::new();
        let mut fixed_tail_bohr = Vec::new();
        let mut shells = 0usize;
        let mut shell_dist = -1.0_f64;
        for (dist_a, atom, unwrapped_a) in &fixed_by_dist {
            if shells == 0 || (dist_a - shell_dist).abs() > tol {
                shells += 1;
                if let Some(limit) = anchor_shells {
                    if shells > limit {
                        break;
                    }
                }
                shell_dist = *dist_a;
            }
            gp_anchor_atoms.push(*atom);
            for val in unwrapped_a {
                fixed_tail_bohr.push(*val * BOHR_PER_ANGSTROM);
            }
        }

        let mut species_map: HashMap<&str, i32> = HashMap::new();
        for sym in frame.symbols {
            let next_id = species_map.len() as i32;
            species_map.entry(sym.as_str()).or_insert(next_id);
        }
        let mut atom_types = Vec::with_capacity(mobile_atoms.len() + gp_anchor_atoms.len());
        let mut atomic_nrs = Vec::with_capacity(mobile_atoms.len() + gp_anchor_atoms.len());
        let mut masses_au = Vec::with_capacity(3 * mobile_atoms.len());
        for &atom in mobile_atoms.iter().chain(gp_anchor_atoms.iter()) {
            let sym = frame.symbols[atom].as_str();
            atom_types.push(species_map[sym]);
            atomic_nrs.push(frame.atomic_nrs[atom]);
        }
        for &atom in &mobile_atoms {
            let m_au = frame.masses_amu[atom] * AMU_TO_AU;
            for _ in 0..3 {
                masses_au.push(m_au);
            }
        }
        Ok(Self {
            n_atoms,
            box_a: frame.box_a,
            angles_deg: frame.angles_deg,
            anchor_atom,
            symbols: frame.symbols.to_vec(),
            mobile_atoms,
            fixed_atoms,
            fixed_positions_a,
            gp_anchor_atoms,
            fixed_tail_bohr,
            atom_types,
            atomic_nrs,
            masses_au,
        })
    }

    pub fn n_mobile_dof(&self) -> usize {
        3 * self.mobile_atoms.len()
    }

    pub fn n_total_dof(&self) -> usize {
        3 * (self.mobile_atoms.len() + self.gp_anchor_atoms.len())
    }

    #[cfg(feature = "gpridge")]
    pub fn gp_spec(&self) -> GpAtomsSpec {
        GpAtomsSpec {
            atom_types: self.atom_types.clone(),
            atomic_nrs: self.atomic_nrs.clone(),
            fixed_tail: self.fixed_tail_bohr.clone(),
        }
    }

    /// Unwrap `positions_a` relative to `ref_positions_a` anchor atom using `minimage::Cell`,
    /// returning the mobile DOFs in Bohr.
    pub fn mobile_bohr(
        &self,
        positions_a: &[f64],
        ref_positions_a: &[f64],
    ) -> Result<Vec<f64>, SiError> {
        if positions_a.len() != 3 * self.n_atoms || ref_positions_a.len() != 3 * self.n_atoms {
            return Err(SiError::value("mobile_bohr coordinate length mismatch"));
        }
        if positions_a.iter().any(|v| !v.is_finite())
            || ref_positions_a.iter().any(|v| !v.is_finite())
        {
            return Err(SiError::value(
                "mobile_bohr received non-finite coordinates",
            ));
        }
        let cell = prepare_cell(
            Cell::from_con_box(self.box_a, self.angles_deg)
                .map_err(|err| SiError::runtime(format!("cell from_con_box: {err}")))?,
        )?;
        let ref_anchor = [
            ref_positions_a[3 * self.anchor_atom],
            ref_positions_a[3 * self.anchor_atom + 1],
            ref_positions_a[3 * self.anchor_atom + 2],
        ];
        let mut out = Vec::with_capacity(self.n_mobile_dof());
        for &atom in &self.mobile_atoms {
            let p = [
                positions_a[3 * atom],
                positions_a[3 * atom + 1],
                positions_a[3 * atom + 2],
            ];
            let delta = displacement(&cell, ref_anchor, p);
            for k in 0..3 {
                out.push((ref_anchor[k] + delta[k]) * BOHR_PER_ANGSTROM);
            }
        }
        Ok(out)
    }

    /// Reconstruct full-cell Cartesian coordinates in Angstrom (in original atom order)
    /// from mobile Bohr coordinates.
    pub fn full_positions_a(&self, x_mobile_bohr: &[f64]) -> Result<Vec<f64>, SiError> {
        if x_mobile_bohr.len() != self.n_mobile_dof() {
            return Err(SiError::value("mobile coordinate length mismatch"));
        }
        let mut out = vec![0.0; 3 * self.n_atoms];
        for (slot, &atom) in self.mobile_atoms.iter().enumerate() {
            for k in 0..3 {
                out[3 * atom + k] = x_mobile_bohr[3 * slot + k] / BOHR_PER_ANGSTROM;
            }
        }
        for (slot, &atom) in self.fixed_atoms.iter().enumerate() {
            for k in 0..3 {
                out[3 * atom + k] = self.fixed_positions_a[3 * slot + k];
            }
        }
        Ok(out)
    }

    /// Pack full-atom forces (eV/Angstrom, original atom order) into GP-ordered
    /// energy gradients (Hartree/Bohr, mobile atoms followed by GP anchor atoms).
    pub fn gp_gradient_au(&self, forces_ev_a: &[f64]) -> Result<Vec<f64>, SiError> {
        if forces_ev_a.len() != 3 * self.n_atoms {
            return Err(SiError::value("force length mismatch"));
        }
        let scale = HARTREE_PER_EV / BOHR_PER_ANGSTROM;
        let mut grad = Vec::with_capacity(self.n_total_dof());
        for &atom in self.mobile_atoms.iter().chain(self.gp_anchor_atoms.iter()) {
            for k in 0..3 {
                grad.push(-forces_ev_a[3 * atom + k] * scale);
            }
        }
        Ok(grad)
    }
}

/// One POSIX single-quoted word. A `'` inside `text` is `'\''`.
fn shell_single_quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('\'');
    for ch in text.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Replace `{SOCK}` with `sock` as one shell word.
fn shell_command_with_sock(template: &str, sock: &str) -> String {
    template.replace("{SOCK}", &shell_single_quote(sock))
}

/// One worker response line, at most `limit` bytes, including the newline.
///
/// A socket read that expires is [`SiError::DftSocketTimeout`]. A line that
/// fills `limit` without a newline is [`SiError::DftResponseTooLong`].
fn read_worker_line(
    reader: &mut impl BufRead,
    limit: usize,
    waited_ms: u64,
) -> Result<String, SiError> {
    let mut line = String::new();
    let n = std::io::Read::take(&mut *reader, limit as u64)
        .read_line(&mut line)
        .map_err(|err| {
            if err.kind() == ErrorKind::TimedOut || err.kind() == ErrorKind::WouldBlock {
                SiError::DftSocketTimeout { waited_ms }
            } else {
                SiError::runtime(format!("read DFT response: {err}"))
            }
        })?;
    if n == limit && !line.ends_with('\n') {
        return Err(SiError::DftResponseTooLong { limit });
    }
    Ok(line)
}

pub fn parse_worker_response(
    line: &str,
    expected_forces: usize,
) -> Result<(f64, Vec<f64>, f64), SiError> {
    let (energy_ev, forces_ev_a, wall_s) = decode_worker_response(line, expected_forces)?;
    if !energy_ev.is_finite() {
        return Err(SiError::runtime("DFT worker returned non-finite energy_ev"));
    }
    if forces_ev_a.len() != expected_forces {
        return Err(SiError::runtime(format!(
            "DFT worker returned {} force components, expected {expected_forces}",
            forces_ev_a.len()
        )));
    }
    for value in &forces_ev_a {
        if !value.is_finite() {
            return Err(SiError::runtime(
                "DFT worker returned non-finite force entry",
            ));
        }
    }
    if !(wall_s.is_finite() && wall_s >= 0.0) {
        return Err(SiError::runtime("DFT worker returned invalid wall_s"));
    }
    Ok((energy_ev, forces_ev_a, wall_s))
}

fn decode_worker_response(
    line: &str,
    expected_forces: usize,
) -> Result<(f64, Vec<f64>, f64), SiError> {
    use serde::de::{
        DeserializeSeed, Deserializer, Error as DeError, IgnoredAny, MapAccess, SeqAccess, Visitor,
    };

    struct RespVisitor {
        expected_forces: usize,
    }

    impl<'de> Visitor<'de> for RespVisitor {
        type Value = (f64, Vec<f64>, f64);

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a DFT worker response")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut energy_ev = None;
            let mut forces_ev_a = None;
            let mut wall_s = None;
            while let Some(key) = map.next_key::<&str>()? {
                match key {
                    "energy_ev" => energy_ev = Some(map.next_value()?),
                    "wall_s" => wall_s = Some(map.next_value()?),
                    "forces_ev_a" => {
                        forces_ev_a = Some(map.next_value_seed(ForceCap(self.expected_forces))?);
                    }
                    _ => {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
            }
            Ok((
                energy_ev.ok_or_else(|| DeError::missing_field("energy_ev"))?,
                forces_ev_a.ok_or_else(|| DeError::missing_field("forces_ev_a"))?,
                wall_s.ok_or_else(|| DeError::missing_field("wall_s"))?,
            ))
        }
    }

    struct ForceCap(usize);

    impl<'de> DeserializeSeed<'de> for ForceCap {
        type Value = Vec<f64>;

        fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_seq(ForceVisitor(self.0))
        }
    }

    struct ForceVisitor(usize);

    impl<'de> Visitor<'de> for ForceVisitor {
        type Value = Vec<f64>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("force components")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Vec<f64>, A::Error>
        where
            A: SeqAccess<'de>,
        {
            // Store at most the expected 3N components. One extra element is a refusal
            // and is not kept.
            let mut out = Vec::with_capacity(self.0);
            loop {
                if out.len() == self.0 {
                    if seq.next_element::<f64>()?.is_some() {
                        return Err(DeError::custom(format!(
                            "DFT_FORCE_CAP:{}:{}",
                            self.0.saturating_add(1),
                            self.0
                        )));
                    }
                    break;
                }
                match seq.next_element::<f64>()? {
                    Some(value) => out.push(value),
                    None => break,
                }
            }
            Ok(out)
        }
    }

    let mut de = serde_json::Deserializer::from_str(line);
    let parsed = de
        .deserialize_any(RespVisitor { expected_forces })
        .map_err(|err| worker_decode_error(&err.to_string(), expected_forces))?;
    de.end()
        .map_err(|err| SiError::runtime(format!("DFT worker response is not valid JSON: {err}")))?;
    Ok(parsed)
}

fn worker_decode_error(text: &str, expected_forces: usize) -> SiError {
    if text.starts_with("DFT_FORCE_CAP:") {
        SiError::runtime(format!(
            "DFT worker returned more than {expected_forces} force components, expected {expected_forces}"
        ))
    } else {
        SiError::runtime(format!("DFT worker response is not valid JSON: {text}"))
    }
}

struct WorkerTransport {
    child: Option<Child>,
    sock_path: Option<PathBuf>,
    writer: UnixStream,
}

impl Drop for WorkerTransport {
    fn drop(&mut self) {
        let _ = self.writer.write_all(b"{\"cmd\":\"quit\"}\n");
        let _ = self.writer.flush();
        if let Some(child) = &mut self.child {
            let _ = child.wait();
        }
        if let Some(path) = &self.sock_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

type ForceCallback = Box<dyn FnMut(&[f64]) -> Result<(f64, Vec<f64>), SiError> + Send>;

fn poll_worker_socket(
    child: &mut Child,
    sock_path: &Path,
    timeout: Duration,
) -> Result<(), SiError> {
    let started = Instant::now();
    loop {
        if sock_path.exists() {
            return Ok(());
        }
        if let Some(status) = child
            .try_wait()
            .map_err(|err| SiError::runtime(format!("poll DFT worker: {err}")))?
        {
            return Err(SiError::runtime(format!(
                "DFT worker exited with {status} before opening {}",
                sock_path.display()
            )));
        }
        if started.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            let waited_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
            return Err(SiError::DftSocketTimeout { waited_ms });
        }
        let remaining = timeout.saturating_sub(started.elapsed());
        let slice = Duration::from_millis(50).min(remaining);
        if !slice.is_zero() {
            std::thread::sleep(slice);
        }
    }
}

/// Persistent DFT PES routed through `RgpotGate`.
///
/// Second derivatives are unsupported here: `DftPes` never forms a finite-difference
/// or dense Hessian. Curvature enters solely through `GpCurvaturePes::directional`
/// (`gpr_model_predict_hessian_action_checked`, ABI 1.12).
pub struct DftPes {
    gate: RgpotGate<ForceCallback>,
    layout: CrystalLayout,
    full_gradients: Arc<Mutex<HashMap<Vec<u64>, Vec<f64>>>>,
    _transport: Arc<Mutex<WorkerTransport>>,
}

impl DftPes {
    /// Spawn a persistent DFT worker command and connect through `RgpotGate`.
    ///
    /// `{SOCK}` is replaced by the socket path as one POSIX shell word, so a
    /// space or a `;` in the path is not a shell separator.
    pub fn spawn_command(
        cmd_template: &str,
        sock_path: &Path,
        layout: CrystalLayout,
        log_path: Option<&Path>,
    ) -> Result<Self, SiError> {
        if sock_path.exists() {
            std::fs::remove_file(sock_path).map_err(|err| {
                SiError::runtime(format!(
                    "remove stale socket {}: {err}",
                    sock_path.display()
                ))
            })?;
        }
        if let Some(parent) = sock_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|err| {
                    SiError::runtime(format!("create socket dir {}: {err}", parent.display()))
                })?;
            }
        }
        let sock_str = sock_path
            .to_str()
            .ok_or_else(|| SiError::value("DFT socket path is not valid UTF-8"))?;
        let full_cmd = shell_command_with_sock(cmd_template, sock_str);
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(&full_cmd)
            .stdin(Stdio::null())
            .spawn()
            .map_err(|err| SiError::runtime(format!("spawn DFT worker `{full_cmd}`: {err}")))?;
        poll_worker_socket(&mut child, sock_path, DFT_SOCKET_WAIT)?;

        Self::connect_with_child(
            Some(child),
            Some(sock_path.to_path_buf()),
            sock_path,
            layout,
            log_path,
            DFT_SOCKET_WAIT,
        )
    }

    pub fn connect_socket(
        sock_path: &Path,
        layout: CrystalLayout,
        log_path: Option<&Path>,
    ) -> Result<Self, SiError> {
        Self::connect_with_child(None, None, sock_path, layout, log_path, DFT_SOCKET_WAIT)
    }

    fn connect_with_child(
        child: Option<Child>,
        owned_sock: Option<PathBuf>,
        sock_path: &Path,
        layout: CrystalLayout,
        log_path: Option<&Path>,
        read_timeout: Duration,
    ) -> Result<Self, SiError> {
        let stream = UnixStream::connect(sock_path).map_err(|err| {
            SiError::runtime(format!("connect DFT socket {}: {err}", sock_path.display()))
        })?;
        let reader_stream = stream
            .try_clone()
            .map_err(|err| SiError::runtime(format!("clone DFT socket: {err}")))?;
        reader_stream
            .set_read_timeout(Some(read_timeout))
            .map_err(|err| SiError::runtime(format!("set DFT socket read timeout: {err}")))?;
        let mut reader = BufReader::new(reader_stream);
        let waited_ms = u64::try_from(read_timeout.as_millis()).unwrap_or(u64::MAX);
        let writer = stream;
        let transport = Arc::new(Mutex::new(WorkerTransport {
            child,
            sock_path: owned_sock,
            writer,
        }));
        let transport_cb = Arc::clone(&transport);
        let mut log_file = match log_path {
            Some(path) => Some(std::fs::File::create(path).map_err(|err| {
                SiError::runtime(format!("create DFT log {}: {err}", path.display()))
            })?),
            None => None,
        };
        let layout_cb = layout.clone();
        let n_forces = 3 * layout.n_atoms;
        let n_mob = layout.n_mobile_dof();
        let started = Instant::now();
        let mut call_idx = 0u64;
        let full_gradients = Arc::new(Mutex::new(HashMap::<Vec<u64>, Vec<f64>>::new()));
        let full_cb = Arc::clone(&full_gradients);

        let callback: ForceCallback = Box::new(move |x_bohr: &[f64]| {
            let pos_a = layout_cb.full_positions_a(x_bohr)?;
            let mut req = String::from("{\"positions_a\":[");
            for (i, val) in pos_a.iter().enumerate() {
                if i > 0 {
                    req.push(',');
                }
                req.push_str(&format!("{val:.17}"));
            }
            req.push_str("]}\n");
            {
                let mut guard = transport_cb
                    .lock()
                    .map_err(|_| SiError::runtime("DFT transport lock poisoned"))?;
                guard
                    .writer
                    .write_all(req.as_bytes())
                    .and_then(|_| guard.writer.flush())
                    .map_err(|err| SiError::runtime(format!("write DFT request: {err}")))?;
            }
            let line = read_worker_line(&mut reader, DFT_WORKER_LINE_MAX, waited_ms)?;
            if line.is_empty() {
                return Err(SiError::runtime(
                    "DFT worker closed connection unexpectedly",
                ));
            }
            let (energy_ev, forces_ev_a, dft_wall_s) = parse_worker_response(&line, n_forces)?;
            let energy_ha = energy_ev * HARTREE_PER_EV;
            let grad_gp = layout_cb.gp_gradient_au(&forces_ev_a)?;
            let grad_mob = grad_gp[..n_mob].to_vec();
            let key: Vec<u64> = x_bohr.iter().map(|v| v.to_bits()).collect();
            {
                let mut guard = full_cb
                    .lock()
                    .map_err(|_| SiError::runtime("DFT full-gradient map poisoned"))?;
                guard.insert(key, grad_gp);
            }
            call_idx = call_idx
                .checked_add(1)
                .ok_or_else(|| SiError::runtime("DFT call count overflowed"))?;
            if let Some(f) = &mut log_file {
                let gmax_ev_a = grad_mob.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
                    / HARTREE_PER_EV
                    * BOHR_PER_ANGSTROM;
                writeln!(
                        f,
                        "{{\"call\":{call_idx},\"energy_ha\":{energy_ha:.12},\"energy_ev\":{energy_ev:.9},\"gmax_mobile_ev_a\":{gmax_ev_a:.6e},\"dft_wall_s\":{dft_wall_s:.3},\"elapsed_s\":{:.3}}}",
                        started.elapsed().as_secs_f64()
                    )
                    .map_err(|err| SiError::runtime(format!("write DFT log: {err}")))?;
            }
            Ok((energy_ha, grad_mob))
        });

        Ok(Self {
            gate: RgpotGate::new(callback),
            layout,
            full_gradients,
            _transport: transport,
        })
    }

    #[cfg(test)]
    fn from_callback(layout: CrystalLayout, callback: ForceCallback) -> Self {
        let (writer, _reader) = UnixStream::pair().expect("socket pair");
        Self {
            gate: RgpotGate::new(callback),
            layout,
            full_gradients: Arc::new(Mutex::new(HashMap::new())),
            _transport: Arc::new(Mutex::new(WorkerTransport {
                child: None,
                sock_path: None,
                writer,
            })),
        }
    }

    pub fn calls(&self) -> u64 {
        self.gate.calls()
    }

    pub fn hits(&self) -> u64 {
        self.gate.hits()
    }

    pub fn layout(&self) -> &CrystalLayout {
        &self.layout
    }

    pub fn full_gradient_for(&self, x_mobile_bohr: &[f64]) -> Result<Vec<f64>, SiError> {
        let key: Vec<u64> = x_mobile_bohr.iter().map(|v| v.to_bits()).collect();
        let guard = self
            .full_gradients
            .lock()
            .map_err(|_| SiError::runtime("DFT full-gradient map poisoned"))?;
        guard
            .get(&key)
            .cloned()
            .ok_or_else(|| SiError::runtime("full DFT gradient missing for cached geometry"))
    }
}

impl Pes for DftPes {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.try_evaluate(xs, n_geom, n_dof, deriv)
            .unwrap_or_else(|error| panic!("DftPes::evaluate: {error}"))
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        if n_dof != self.layout.n_mobile_dof() {
            return Err(SiError::value("DftPes: n_dof mismatch"));
        }
        if deriv >= 2 {
            return Err(SiError::runtime(
                "DftPes never forms a dense Hessian; use GpCurvaturePes::directional",
            ));
        }
        let batch = self.gate.evaluate(xs, n_geom, n_dof, deriv);
        if let Some(error) = self.gate.take_failure() {
            return Err(error);
        }
        if batch.energy.len() != n_geom || batch.energy.iter().any(|value| !value.is_finite()) {
            return Err(SiError::runtime(
                "DFT energy batch is missing or not finite",
            ));
        }
        if deriv >= 1 {
            match batch.gradient.as_deref() {
                Some(gradient)
                    if gradient.len() == n_geom * n_dof
                        && gradient.iter().all(|value| value.is_finite()) => {}
                _ => {
                    return Err(SiError::runtime(
                        "DFT gradient batch is missing or not finite",
                    ));
                }
            }
        }
        Ok(batch)
    }
}

/// Sum `ln(2 sinh(beta * omega / 2))` over the stable tail.
///
/// The first `expected_neg` entries are skipped. They are not a partition
/// of the spectrum at its center: each skipped eigenvalue must be finite
/// and negative, and `beta` must be finite.
pub fn spectrum_log_2sinh(
    eigenvalues: &[f64],
    beta: f64,
    expected_neg: usize,
) -> Result<(f64, Option<f64>), SiError> {
    if !beta.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("beta"),
        });
    }
    if eigenvalues.len() < expected_neg {
        return Err(SiError::index(
            expected_neg,
            eigenvalues.iter().filter(|&&v| v < 0.0).count(),
        ));
    }
    for &lam in eigenvalues.iter().take(expected_neg) {
        if !lam.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("skipped eigenvalue"),
            });
        }
        if lam >= 0.0 {
            return Err(SiError::value("skipped eigenvalue has the wrong sign"));
        }
    }
    let n_neg = eigenvalues.iter().filter(|&&v| v < 0.0).count();
    if n_neg != expected_neg {
        return Err(SiError::index(expected_neg, n_neg));
    }
    let scale = eigenvalues.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let rounding = (eigenvalues.len() as f64) * f64::EPSILON * scale;
    let unstable = if expected_neg == 1 {
        Some(eigenvalues[0])
    } else {
        None
    };
    let mut sum = 0.0;
    for &lam in eigenvalues.iter().skip(expected_neg) {
        if !lam.is_finite() || lam <= rounding {
            return Err(SiError::runtime(format!(
                "non-positive vibrational mode {lam:.6e} (rounding {rounding:.6e})"
            )));
        }
        sum += log_two_sinh(0.5 * beta * lam.sqrt())?;
    }
    Ok((sum, unstable))
}

/// Reactant `ln(2 sinh)` with the surface's rigid modes removed.
///
/// `rigid` is [`crate::spectral::rigid_modes`] for that surface, not a guess
/// at the smallest eigenvalues. Near-zero modes are the rounding floor plus,
/// when one gap is at least [`RIGID_EIGENVALUE_GAP`], the cluster below that
/// gap. The count has to equal `rigid`. A different count is
/// [`SiError::ReactantRigidCount`].
pub fn reactant_log_2sinh(eigenvalues: &[f64], beta: f64, rigid: usize) -> Result<f64, SiError> {
    if !beta.is_finite() {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("beta"),
        });
    }
    let n_neg = eigenvalues.iter().filter(|&&v| v < 0.0).count();
    if n_neg != 0 {
        return Err(SiError::index(0, n_neg));
    }
    for &lam in eigenvalues {
        if !lam.is_finite() {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("eigenvalue"),
            });
        }
    }
    let scale = eigenvalues.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let rounding = (eigenvalues.len() as f64) * f64::EPSILON * scale;
    let (near_zero, cutoff) = near_zero_partition(eigenvalues, rounding);
    if near_zero != rigid {
        return Err(SiError::ReactantRigidCount { near_zero, rigid });
    }
    let mut sum = 0.0;
    for &lam in eigenvalues {
        if lam <= cutoff {
            continue;
        }
        sum += log_two_sinh(0.5 * beta * lam.sqrt())?;
    }
    Ok(sum)
}

/// How far the learned curvature `curvature` at `x` along the unit vector `u` is from the
/// slope of the learned force between `x - step u` and `x + step u`.
///
/// Forces bought at both ends fix that slope. The curvature between them is the choice of
/// the fit, and it can be off by several posterior deviations, because these take the
/// fitted lengths of the kernel for known.
#[cfg(feature = "gpridge")]
fn curvature_beside_its_slope<O: Pes>(
    pes: &mut GpCurvaturePes<O>,
    x: &[f64],
    u: &[f64],
    step: f64,
    curvature: f64,
) -> Result<f64, SiError> {
    let d = x.len();
    let ends: Vec<f64> = [-step, step]
        .iter()
        .flat_map(|side| x.iter().zip(u).map(move |(&c, &a)| c + side * a))
        .collect();
    pes.set_phase(Phase::Surrogate);
    let forces = pes.try_evaluate(&ends, 2, d, 1)?;
    let gradient = forces
        .gradient
        .as_ref()
        .ok_or_else(|| SiError::runtime("the learned surface gave no gradient"))?;
    let rise: f64 = (0..d).map(|a| u[a] * (gradient[d + a] - gradient[a])).sum();
    let beside = (curvature - rise / (2.0 * step)).abs();
    if !beside.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(beside)
}

/// Error of `Σ ln(2 sinh(β ω / 2))` over the stable motions of a learned Hessian at `x`,
/// to first order: its posterior deviation, and in each motion the noise of a curvature
/// from forces `step` away, `gradient_noise / step`, and what the learned curvature is
/// beside the slope of the force over that step. The first `skipped` motions are left out.
#[cfg(feature = "gpridge")]
pub fn learned_log_2sinh_error<O: Pes>(
    pes: &mut GpCurvaturePes<O>,
    x: &[f64],
    masses: &[f64],
    spectrum: &crate::index::VibrationalSpectrum,
    beta: f64,
    skipped: usize,
    gradient_noise: f64,
    step: f64,
) -> Result<f64, SiError> {
    let d = x.len();
    let mut weight = vec![0.0; d * d];
    let mut beside = 0.0;
    let motions = spectrum
        .eigenvalues
        .iter()
        .zip(&spectrum.eigenvectors_mw)
        .skip(skipped);
    for (&eigenvalue, mode) in motions {
        let omega = eigenvalue.sqrt();
        let slope = 0.25 * beta / (omega * (0.5 * beta * omega).tanh());
        if !(slope.is_finite() && slope > 0.0) {
            return Err(SiError::NonFiniteCurvature);
        }
        for a in 0..d {
            for b in 0..d {
                weight[a * d + b] += slope * mode[a] * mode[b] / (masses[a] * masses[b]).sqrt();
            }
        }
        let mut along: Vec<f64> = mode.iter().zip(masses).map(|(v, m)| v / m.sqrt()).collect();
        let length = along.iter().map(|v| v * v).sum::<f64>().sqrt();
        along.iter_mut().for_each(|v| *v /= length);
        let square = length * length;
        beside +=
            slope * square * curvature_beside_its_slope(pes, x, &along, step, eigenvalue / square)?;
    }
    let trace: f64 = weight.iter().step_by(d + 1).sum();
    let error =
        pes.hessian_trace_variance(x, &weight)?.sqrt() + trace * gradient_noise / step + beside;
    if !error.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(error)
}

/// How many steps away the next pair of forces along the column `axis` of `axes` goes: one
/// more than the farthest pair in `bought`, a direction and its steps, that lies closest to
/// that column. New forces turn the axes and change their order, so neither an index nor a
/// number of pairs says which places are taken.
#[cfg(any(test, feature = "gpridge"))]
fn next_reach(bought: &[(Vec<f64>, usize)], axes: &[f64], axis: usize) -> usize {
    let overlap = |u: &[f64], column: usize| -> f64 {
        let along = axes.iter().skip(column).step_by(u.len());
        u.iter().zip(along).map(|(a, b)| a * b).sum::<f64>().abs()
    };
    let closest = |u: &[f64]| {
        (0..u.len()).max_by(|&a, &b| overlap(u, a).total_cmp(&overlap(u, b))) == Some(axis)
    };
    let farthest = bought
        .iter()
        .filter(|(u, _)| closest(u))
        .map(|&(_, steps)| steps);
    1 + farthest.max().unwrap_or(0)
}

/// What [`learn_curvature_along_orbit`] reached.
#[cfg(feature = "gpridge")]
#[derive(Debug, Clone, Copy)]
pub struct OrbitCurvature {
    /// Error of `-(1/2) ln|det|` from the learned curvatures along the whole orbit.
    pub error: f64,
    /// The part of it that is the posterior deviation of the surface.
    pub deviation: f64,
    /// The part that the noise of the forces has in a curvature from one pair.
    pub noise: f64,
    /// The part that the learned curvature has beside the slope of the learned force.
    pub beside: f64,
    /// Geometries where forces were bought.
    pub forces: usize,
}

/// Buy forces beside the orbit until its determinant is known within their noise, and
/// return the error that is left.
///
/// Forces on the orbit say little about the curvature across it. To first order a change
/// `dH` of the Hessian moves `-(1/2) ln|det|` by the mean over the period of `tr(A dH)`,
/// with the weight `A` of the orbit's fluctuations. The posterior deviation of that trace,
/// averaged over the period, is the deviation of the determinant if all times err
/// together, and is above it otherwise.
///
/// Forces are bought in pairs, `step` to both sides of the orbit, at the time where the
/// deviation is largest and along the axis of `A` that has most of it. The rule for the
/// end is that of [`active_curvature_refine`]: the deviation is at most what the noise
/// of the forces does to a curvature from such a pair.
///
/// The error is the deviation, that noise, and what the learned curvature is beside the
/// slope of the learned force over a step, as in [`learned_log_2sinh_error`].
///
/// # Errors
///
/// A curvature that is not known gives no error but a refusal:
///
/// - a place on the orbit, or a step beside it, that is outside what the surface knows;
/// - a motion on which the learned surface does not depend, so that its deviation is zero
///   and means nothing. gpridge also gives zero for a variance below its own rounding. That
///   is a well-known curvature and no refusal, if the curvature is above `gradient_noise /
///   step`. The noise of that motion is in the error all the same;
/// - [`SiError::UnsettledCurvature`] when the deviation is still above the noise after as
///   many pairs as the nodes of the determinant have axes.
#[cfg(feature = "gpridge")]
pub fn learn_curvature_along_orbit<O: Pes>(
    pes: &mut GpCurvaturePes<O>,
    orbit: &HillVerifyOrbit<'_>,
    gradient_noise: f64,
    step: f64,
    counter: &mut CallCounter,
) -> Result<OrbitCurvature, SiError> {
    let d = orbit.masses.len();
    if !(gradient_noise.is_finite() && gradient_noise >= 0.0 && step.is_finite() && step > 0.0) {
        return Err(SiError::value(
            "the curvature along an orbit needs a finite noise and a positive step",
        ));
    }
    let hill_orbit = HillOrbit {
        coeff: orbit.coeff,
        k_count: orbit.k_count,
        masses: orbit.masses,
        beta: orbit.beta,
        n_remove: hill_n_remove(orbit.motion, d)?,
    };
    let noise = gradient_noise / step;
    let mut nq = orbit.min_nq.max(8);
    let mut pairs: HashMap<Vec<u64>, Vec<(Vec<f64>, usize)>> = HashMap::new();
    let mut forces = 0;
    let mut depends_on_every_motion = false;
    loop {
        pes.set_phase(Phase::Surrogate);
        let mut sample = |pes: &mut GpCurvaturePes<O>, nq: usize| {
            fluctuation_samples(
                orbit.coeff,
                orbit.k_count,
                orbit.beta,
                orbit.masses,
                pes,
                counter,
                nq,
            )
        };
        let (mut w, mut path) = sample(pes, nq)?;
        // A finer grid can find a stiffer place, which needs a finer one again.
        loop {
            let needed = nodes_for_weights(&w, nq, d, orbit.beta)?.next_power_of_two();
            if needed <= nq {
                break;
            }
            nq = needed;
            (w, path) = sample(pes, nq)?;
        }
        if !depends_on_every_motion {
            for (x, block) in path
                .chunks_exact(d)
                .zip(w.chunks_exact(d * d))
                .take(nq / 2 + 1)
            {
                let hessian: Vec<f64> = (0..d * d)
                    .map(|cell| {
                        block[cell] * (orbit.masses[cell / d] * orbit.masses[cell % d]).sqrt()
                    })
                    .collect();
                let (curvatures, vectors) = linalg::eigh(&hessian, d)?;
                for (axis, curvature) in curvatures.iter().enumerate() {
                    let along: Vec<f64> = (0..d * d)
                        .map(|cell| vectors[cell / d * d + axis] * vectors[cell % d * d + axis])
                        .collect();
                    let rounded_away = pes.hessian_trace_variance(x, &along)? <= 0.0;
                    if rounded_away && (noise <= 0.0 || curvature.abs() <= noise) {
                        return Err(SiError::runtime(
                            "the learned surface has no variance of the curvature along one direction beside the orbit, and no curvature above the noise of the forces: it does not depend on that motion, or the noise is too small for its arithmetic",
                        ));
                    }
                }
            }
            depends_on_every_motion = true;
        }
        let weights = curvature_weights(&hill_orbit, &w, nq)?;
        let mut deviations = Vec::with_capacity(weights.len());
        let mut noises = Vec::with_capacity(weights.len());
        let mut axes = Vec::with_capacity(weights.len());
        for (x, weight) in path.chunks_exact(d).zip(&weights) {
            deviations.push(pes.hessian_trace_variance(x, weight)?.sqrt());
            let (sizes, vectors) = linalg::eigh(weight, d)?;
            noises.push(noise * sizes.iter().map(|size| size.abs()).sum::<f64>());
            axes.push((sizes, vectors));
        }
        let axis_of = |t: usize, axis: usize| -> Vec<f64> {
            (0..d).map(|row| axes[t].1[row * d + axis]).collect()
        };
        let deviation = period_mean(&deviations);
        let allowed = period_mean(&noises);
        if !(deviation.is_finite() && allowed.is_finite()) {
            return Err(SiError::NonFiniteCurvature);
        }
        let limit = action_tolerance() + allowed;
        if deviation <= limit {
            let mut besides = Vec::with_capacity(weights.len());
            for (t, x) in path.chunks_exact(d).take(weights.len()).enumerate() {
                let mut beside = 0.0;
                for (axis, size) in axes[t].0.iter().enumerate() {
                    let u = axis_of(t, axis);
                    let curvature: f64 = pes
                        .directional(x, &u)?
                        .value
                        .iter()
                        .zip(&u)
                        .map(|(a, b)| a * b)
                        .sum();
                    beside += size.abs() * curvature_beside_its_slope(pes, x, &u, step, curvature)?;
                }
                besides.push(beside);
            }
            let beside = period_mean(&besides);
            let error = deviation + allowed + beside;
            if !error.is_finite() {
                return Err(SiError::NonFiniteCurvature);
            }
            return Ok(OrbitCurvature {
                error,
                deviation,
                noise: allowed,
                beside,
                forces,
            });
        }
        // One pair for each axis of each node is more than a surface can need.
        if forces >= 2 * d * weights.len() {
            return Err(SiError::UnsettledCurvature {
                worst_ratio: deviation / limit,
                passes_run: forces / 2,
                probes_added: forces,
            });
        }
        let widest = |values: &[f64]| {
            (0..values.len())
                .max_by(|&a, &b| values[a].total_cmp(&values[b]))
                .unwrap_or(0)
        };
        let t = widest(&deviations);
        let x = &path[t * d..][..d];
        let mut parts = Vec::with_capacity(d);
        for (axis, size) in axes[t].0.iter().enumerate() {
            let u = axis_of(t, axis);
            let along: Vec<f64> = (0..d * d)
                .map(|cell| size * u[cell / d] * u[cell % d])
                .collect();
            parts.push(pes.hessian_trace_variance(x, &along)?);
        }
        let axis = widest(&parts);
        let u = axis_of(t, axis);
        let bought = pairs
            .entry(x.iter().map(|c| c.to_bits()).collect())
            .or_default();
        let steps = next_reach(bought, &axes[t].1, axis);
        let reach = steps as f64 * step;
        let places: Vec<f64> = [reach, -reach]
            .iter()
            .flat_map(|side| x.iter().zip(&u).map(move |(c, a)| c + side * a))
            .collect();
        bought.push((u, steps));
        pes.acquire(&places, 2)?;
        forces += 2;
    }
}

/// Rigid-mode count of `motion` for a coordinate vector of length `dof`.
///
/// [`crate::spectral::ExternalMotion::None`] is zero, including when `dof`
/// is not a multiple of three. A molecule or a periodic cell needs three
/// coordinates per atom.
pub fn reactant_rigid_count(
    motion: crate::spectral::ExternalMotion,
    dof: usize,
) -> Result<usize, SiError> {
    let Some(atoms) = crate::spectral::cartesian_atoms(dof) else {
        if matches!(motion, crate::spectral::ExternalMotion::None) {
            return Ok(0);
        }
        return Err(SiError::value(
            "Cartesian rigid modes require three coordinates per atom",
        ));
    };
    Ok(crate::spectral::rigid_modes(motion, atoms).count())
}

/// `(count, cutoff)`. Eigenvalues at or below `cutoff` are the near-zero set.
fn near_zero_partition(eigenvalues: &[f64], rounding: f64) -> (usize, f64) {
    let mut above = Vec::new();
    let mut zeros = 0usize;
    for &lam in eigenvalues {
        if lam <= rounding {
            zeros += 1;
        } else {
            above.push(lam);
        }
    }
    if above.len() < 2 {
        return (zeros, rounding);
    }
    above.sort_by(|a, b| a.total_cmp(b));
    let mut best_at = 0usize;
    let mut best_ratio = 0.0;
    for i in 0..above.len() - 1 {
        let ratio = above[i + 1] / above[i];
        if ratio > best_ratio {
            best_ratio = ratio;
            best_at = i;
        }
    }
    if best_ratio >= RIGID_EIGENVALUE_GAP {
        let cutoff = above[best_at];
        (zeros + best_at + 1, cutoff)
    } else {
        (zeros, rounding)
    }
}

/// `hill_raw + phase + ts_log_2sinh − action` on one surface.
pub fn ln_kappa_from_ts_product(
    hill_raw: f64,
    phase: f64,
    ts_log_2sinh: f64,
    action: f64,
) -> Result<f64, SiError> {
    let ln_kappa = hill_raw + phase + ts_log_2sinh - action;
    if !hill_raw.is_finite()
        || !phase.is_finite()
        || !ts_log_2sinh.is_finite()
        || !action.is_finite()
        || !ln_kappa.is_finite()
    {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(ln_kappa)
}

#[cfg(feature = "gpridge")]
fn orthogonal_complement(probed: &[Vec<f64>], d: usize) -> Result<Vec<Vec<f64>>, SiError> {
    let mut basis = Vec::new();
    for axis in 0..d {
        let mut vec = vec![0.0; d];
        vec[axis] = 1.0;
        let mut against = probed.to_vec();
        against.extend(basis.iter().cloned());
        reorthogonalize(&mut vec, &against, &[])?;
        let norm: f64 = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > crate::cbe::SMALLEST_START {
            for v in &mut vec {
                *v /= norm;
            }
            basis.push(vec);
        }
    }
    Ok(basis)
}

/// A returned refine ratio is a measured bar in ln κ.
///
/// Infinity or NaN is [`SiError::NonFiniteCurvature`], not a finite ratio.
#[cfg(any(test, feature = "gpridge"))]
fn measured_refine_ratio(ratio: f64) -> Result<f64, SiError> {
    if ratio.is_finite() {
        Ok(ratio)
    } else {
        Err(SiError::NonFiniteCurvature)
    }
}

/// `settled == false` is a typed refusal. A non-finite ratio stays
/// [`SiError::NonFiniteCurvature`]. The finite ratio is returned only when
/// the refinement settled, and that is the only value a rate may follow.
#[cfg(any(test, feature = "gpridge"))]
fn settled_refine_ratio(
    settled: bool,
    worst_ratio: f64,
    passes_run: usize,
    probes_added: usize,
) -> Result<f64, SiError> {
    let worst_ratio = measured_refine_ratio(worst_ratio)?;
    if !settled {
        return Err(SiError::UnsettledCurvature {
            worst_ratio,
            passes_run,
            probes_added,
        });
    }
    Ok(worst_ratio)
}

/// Finite-difference force noise in one direction of the Hill tail,
/// `slope * sigma / delta`. It is part of the published curvature bar.
/// The refinement stop also uses it as a floor, which does not put it
/// into that bar by itself.
#[cfg(any(test, feature = "gpridge"))]
fn hill_force_noise(slope: f64, gradient_noise: f64, delta_step: f64) -> Result<f64, SiError> {
    if !(slope.is_finite() && slope >= 0.0)
        || !(gradient_noise.is_finite() && gradient_noise >= 0.0)
        || !(delta_step.is_finite() && delta_step > 0.0)
    {
        return Err(SiError::NonFiniteCurvature);
    }
    let noise = slope * (gradient_noise / delta_step);
    if !noise.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(noise)
}

/// `|∂φ/∂κ|` for `φ = ln|sinh(a)/a|` (`κ > 0`) and `φ = ln|sin(θ)/θ|` (`κ < 0`),
/// with `a` or `θ = β √|κ/m| / 2`. The two sides meet at `β²/(24 m)` at `κ = 0`.
#[cfg(any(test, feature = "gpridge"))]
fn curvature_log_slope(mean_c: f64, m_eff: f64, beta: f64) -> Result<f64, SiError> {
    if !(mean_c.is_finite() && m_eff.is_finite() && m_eff > 0.0 && beta.is_finite() && beta > 0.0) {
        return Err(SiError::NonFiniteCurvature);
    }
    let limit = beta * beta / (24.0 * m_eff);
    if !limit.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    let curvature = mean_c.abs() / m_eff;
    if curvature == 0.0 {
        return Ok(limit);
    }
    let omega = curvature.sqrt();
    if !(omega.is_finite() && omega > 0.0) {
        return Err(SiError::NonFiniteCurvature);
    }
    let arg = 0.5 * beta * omega;
    let reduced = reduced_hyperbolic(arg, mean_c > 0.0)?;
    let slope = beta * reduced / (4.0 * omega * m_eff);
    if !slope.is_finite() || slope < 0.0 {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(slope)
}

/// `|coth(arg) - 1/arg|` when `positive`, otherwise `|cot(arg) - 1/arg|`.
#[cfg(any(test, feature = "gpridge"))]
fn reduced_hyperbolic(arg: f64, positive: bool) -> Result<f64, SiError> {
    if !(arg.is_finite() && arg > 0.0) {
        return Err(SiError::NonFiniteCurvature);
    }
    if arg < 0.1 {
        let a2 = arg * arg;
        let first = arg / 3.0;
        let second = first * a2 / 15.0;
        let third = second * a2 * 2.0 / 21.0;
        let sum = if positive {
            first - second + third
        } else {
            first + second + third
        };
        if !sum.is_finite() || sum < 0.0 {
            return Err(SiError::NonFiniteCurvature);
        }
        return Ok(sum);
    }
    let value = if positive {
        if arg > 20.0 {
            1.0 - 1.0 / arg
        } else {
            let sinh = arg.sinh();
            if !(sinh.is_finite() && sinh != 0.0) {
                return Err(SiError::NonFiniteCurvature);
            }
            arg.cosh() / sinh - 1.0 / arg
        }
    } else {
        let sine = arg.sin();
        if !(sine.is_finite() && sine != 0.0) {
            return Err(SiError::NonFiniteCurvature);
        }
        (arg.cos() / sine - 1.0 / arg).abs()
    };
    if !value.is_finite() || value < 0.0 {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(value)
}

/// Outcome of [`active_curvature_refine`].
///
/// `settled` is true only when the loop met its ratio. Exhaustion is
/// [`SiError::UnsettledCurvature`], not an Ok report that forces `settled`.
/// `err_u_sum` adds every direction's deviation of the learned force slope, the
/// finite-difference force noise `slope * sigma / delta`, and what the learned curvature
/// is beside that slope, on that pass.
#[cfg(feature = "gpridge")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveRefineOutcome {
    pub probes_added: usize,
    pub settled: bool,
    pub worst_ratio: f64,
    pub passes_run: usize,
    pub err_u_sum: f64,
}

/// Buy gradients around `center` until the learned curvature is known there.
///
/// The stop reads the slope of the learned force over `delta_step`, with the posterior
/// variance of the surface itself. A predicted variance also contains the noise of an
/// observation: with it the ratio never falls below `sqrt(2)` where that noise makes the
/// tolerance, however many gradients are bought.
///
/// Each direction is probed in pairs, at `center ± k delta_step` with `k = 1, 2, ...`,
/// because the third derivative cancels in a pair.
#[cfg(feature = "gpridge")]
pub fn active_curvature_refine<O: Pes>(
    pes: &mut GpCurvaturePes<O>,
    center: &[f64],
    masses: &[f64],
    delta_step: f64,
    gradient_noise: f64,
    beta_eval: f64,
    expected_neg: Option<usize>,
) -> Result<ActiveRefineOutcome, SiError> {
    let d = center.len();
    if d == 0
        || masses.len() != d
        || center.iter().any(|v| !v.is_finite())
        || masses.iter().any(|v| !v.is_finite() || *v <= 0.0)
        || !(delta_step.is_finite() && delta_step > 0.0)
        || !(gradient_noise.is_finite() && gradient_noise >= 0.0)
        || !(beta_eval.is_finite() && beta_eval > 0.0)
    {
        return Err(SiError::value("active_curvature_refine invalid inputs"));
    }
    let bits = |x: &[f64]| -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() };
    let mut probed: HashSet<Vec<u64>> = HashSet::new();
    let mut added = 0usize;
    let mut settled = false;
    let mut last_worst_ratio = 0.0_f64;
    let mut last_err_u_sum = 0.0_f64;
    let mut passes_run = 0usize;
    let max_passes = d.saturating_mul(2).max(1);
    for _pass in 0..max_passes {
        passes_run += 1;
        pes.set_phase(Phase::Surrogate);
        let n_neg = if let Some(exp_neg) = expected_neg {
            match vibrational_spectrum(pes, center, masses, true) {
                Ok(spec) => {
                    let count = spec.eigenvalues.iter().filter(|&&v| v < 0.0).count();
                    Some((count, count == exp_neg))
                }
                Err(SiError::OutsidePredictionSupport(_)) => Some((0, false)),
                Err(err) => return Err(err),
            }
        } else {
            None
        };
        // Re-score all orthonormal directions against the latest retrained GP.
        let complement = orthogonal_complement(&[], d)?;
        if complement.is_empty() {
            settled = true;
            break;
        }

        let mut scored: Vec<(f64, f64, Vec<f64>)> = Vec::with_capacity(complement.len());
        let mut worst_ratio = 0.0_f64;
        let mut worst_err = 0.0_f64;
        let mut err_u_sum = 0.0_f64;
        for u in complement {
            let mean_c = match pes.directional(center, &u) {
                Ok(prod) => {
                    let c: f64 = u.iter().zip(&prod.value).map(|(a, b)| a * b).sum();
                    if !c.is_finite() {
                        return Err(SiError::NonFiniteCurvature);
                    }
                    c
                }
                Err(SiError::OutsidePredictionSupport(_)) => {
                    worst_ratio = f64::INFINITY;
                    scored.push((f64::INFINITY, f64::INFINITY, u));
                    continue;
                }
                Err(err) => return Err(err),
            };
            let mut ends = center.to_vec();
            ends.extend(center.iter().zip(&u).map(|(&c, &a)| c + delta_step * a));
            let covariance = pes.posterior_covariance(&ends, 2)?;
            let order = 2 * (1 + d);
            let mut var_g_dir = 0.0;
            for end in 0..2 {
                for a in 0..d {
                    for b in 0..d {
                        let cell = (2 * (1 + a) + end) * order + 2 * (1 + b) + end;
                        var_g_dir += u[a] * u[b] * covariance[cell];
                    }
                }
            }
            if !var_g_dir.is_finite() {
                return Err(SiError::NonFiniteCurvature);
            }
            // With a noise above zero the exact variance is above zero too, unless the
            // surface does not depend on this direction at all.
            if var_g_dir <= 0.0 {
                return Err(SiError::runtime(
                    "the learned surface has no variance of the force along one direction: it does not depend on that motion, or the noise is too small for its arithmetic",
                ));
            }
            let std_c = var_g_dir.sqrt() / delta_step;
            let m_eff: f64 = masses.iter().zip(&u).map(|(m, c)| m * c * c).sum();
            let slope = curvature_log_slope(mean_c, m_eff, beta_eval)?;
            // The GP piece is what the stop compares. `slope * sigma / delta`
            // is also in that tolerance, and it has to be in the published
            // sum: a zero GP residual is not a zero Hill tail.
            let gp_err = slope * std_c;
            let force_noise = hill_force_noise(slope, gradient_noise, delta_step)?;
            let beside = curvature_beside_its_slope(pes, center, &u, delta_step, mean_c)?;
            let err_u = gp_err + force_noise + slope * beside;
            let tol_u = action_tolerance() / (d as f64) + force_noise;
            let ratio = gp_err / tol_u;
            if !(err_u.is_finite() && ratio.is_finite()) {
                return Err(SiError::NonFiniteCurvature);
            }
            err_u_sum += err_u;
            if !err_u_sum.is_finite() {
                return Err(SiError::NonFiniteCurvature);
            }
            if ratio > worst_ratio {
                worst_ratio = ratio;
                worst_err = gp_err;
            }
            scored.push((ratio, gp_err, u));
        }
        last_worst_ratio = worst_ratio;
        last_err_u_sum = err_u_sum;
        let neg_ok = match n_neg {
            Some((_, ok)) => ok,
            None => true,
        };
        if neg_ok && worst_ratio <= 1.0 {
            settled = true;
            eprintln!(
                "heuristic active curvature settled at center: n_neg={:?}, worst_err={worst_err:.3e}, ratio={worst_ratio:.3}",
                n_neg.map(|(c, _)| c)
            );
            break;
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let failing: Vec<Vec<f64>> = scored
            .iter()
            .filter(|(r, _, _)| *r > 1.0 || !r.is_finite())
            .map(|(_, _, u)| u.clone())
            .collect();
        let candidates: Vec<Vec<f64>> = if failing.is_empty() {
            let half = scored.len().div_ceil(2);
            scored.into_iter().take(half).map(|(_, _, u)| u).collect()
        } else {
            let half = failing.len().div_ceil(2);
            failing.into_iter().take(half).collect()
        };
        let mut batch_xs = Vec::new();
        let mut batch_count = 0usize;
        for dir in &candidates {
            let mut step = delta_step;
            loop {
                let mut bought = false;
                for side in [step, -step] {
                    let probe_x: Vec<f64> = center
                        .iter()
                        .zip(dir)
                        .map(|(&c, &a)| c + side * a)
                        .collect();
                    if probed.insert(bits(&probe_x)) {
                        batch_xs.extend(probe_x);
                        batch_count += 1;
                        bought = true;
                    }
                }
                if bought {
                    break;
                }
                step += delta_step;
            }
        }
        pes.set_phase(Phase::Orbit);
        pes.try_evaluate(&batch_xs, batch_count, d, 1)?;
        added = added
            .checked_add(batch_count)
            .ok_or_else(|| SiError::runtime("active probe count overflowed"))?;
    }
    if !settled && passes_run == max_passes {
        eprintln!(
            "heuristic active curvature hit pass budget at center: ratio={last_worst_ratio:.3}, passes={passes_run}/{max_passes}"
        );
    }
    let worst_ratio = settled_refine_ratio(settled, last_worst_ratio, passes_run, added)?;
    Ok(ActiveRefineOutcome {
        probes_added: added,
        settled,
        worst_ratio,
        passes_run,
        err_u_sum: last_err_u_sum,
    })
}

/// How a Hill grid gap is reported.
///
/// Certified acceptance is only a gap at or below
/// [`crate::hill::LN_KAPPA_CERTIFICATION_BAR`]. A larger gap that is still
/// inside the surrogate noise allowance is [`HillCertification::SurrogateNoiseLimited`]
/// and is not a certified acceptance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HillCertification {
    Certified,
    SurrogateNoiseLimited,
    /// The caller did not supply an orbit residual, so the bar leaves that
    /// error out.
    Incomplete,
}

impl HillCertification {
    pub fn accepted(self) -> bool {
        matches!(self, Self::Certified)
    }

    pub fn status(self) -> &'static str {
        match self {
            Self::Certified => "certified",
            Self::SurrogateNoiseLimited => "surrogate-noise-limited",
            Self::Incomplete => "incomplete",
        }
    }
}

/// Classify `gap` against the certification bar and `noise_allowance`.
///
/// `noise_allowance` may stop the Hill grids. It does not widen certified
/// acceptance. A gap outside that allowance is a refusal.
pub fn certify_hill_gap(gap: f64, noise_allowance: f64) -> Result<HillCertification, SiError> {
    if !gap.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    if gap < 0.0 || !noise_allowance.is_finite() || noise_allowance <= 0.0 {
        return Err(SiError::value(
            "hill certification received a negative gap or an unusable allowance",
        ));
    }
    if gap > noise_allowance {
        return Err(SiError::runtime(
            "Hill grid gap exceeds the surrogate noise allowance",
        ));
    }
    Ok(certification_of(gap))
}

/// `trained − stale`. Both products have to be finite.
fn saddle_product_shift(stale: f64, trained: f64) -> Result<f64, SiError> {
    if !(stale.is_finite() && trained.is_finite()) {
        return Err(SiError::NonFiniteCurvature);
    }
    let shift = trained - stale;
    if !shift.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(shift)
}

/// [`published_ln_kappa_bar`] plus the absolute saddle-product shift.
fn published_ln_kappa_bar_with_shift(
    hill_gap: f64,
    refinement_err_u: &[f64],
    krylov_allowance: f64,
    saddle_shift: f64,
) -> Result<f64, SiError> {
    if !saddle_shift.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    let mut published = published_ln_kappa_bar(hill_gap, refinement_err_u, krylov_allowance)?;
    published += saddle_shift.abs();
    if !published.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(published)
}

/// Certify the published Hill bar with the pre-training saddle product in it.
///
/// `stale_log_2sinh` is the product from before orbit training.
/// `trained_log_2sinh` is the product on the Hill surface. They cancel in
/// ln k, so a Hill gap of zero does not see the difference. The absolute
/// shift is added to the published bar.
///
/// More forces move the product, by about what was not known of it:
/// `saddle_error`, the error of the product from before training
/// ([`learned_log_2sinh_error`]). A larger shift is
/// [`SiError::InconsistentTsProduct`], because that error was then too small.
///
/// `noise_allowance` is for the gap of the Hill grids. The published bar also
/// holds what is not known of the curvatures, and decides only between
/// [`HillCertification::Certified`] and [`HillCertification::SurrogateNoiseLimited`].
pub fn certify_ts_surface(
    hill_gap: f64,
    noise_allowance: f64,
    refinement_err_u: &[f64],
    krylov_allowance: f64,
    stale_log_2sinh: f64,
    trained_log_2sinh: f64,
    saddle_error: f64,
) -> Result<(HillCertification, f64), SiError> {
    if !(saddle_error.is_finite() && saddle_error >= 0.0) {
        return Err(SiError::value(
            "the error of the saddle product is not a finite number from zero up",
        ));
    }
    let shift = saddle_product_shift(stale_log_2sinh, trained_log_2sinh)?;
    if shift.abs() > saddle_error {
        return Err(SiError::InconsistentTsProduct { shift });
    }
    certify_hill_gap(hill_gap, noise_allowance)?;
    let published =
        published_ln_kappa_bar_with_shift(hill_gap, refinement_err_u, krylov_allowance, shift)?;
    Ok((certification_of(published), published))
}

fn certification_of(bar: f64) -> HillCertification {
    if bar <= crate::hill::LN_KAPPA_CERTIFICATION_BAR {
        HillCertification::Certified
    } else {
        HillCertification::SurrogateNoiseLimited
    }
}

/// Instanton certification from the pre-orbit spectrum and the trained one.
///
/// Production passes the eigenvalues taken before `solve_orbit` and the
/// eigenvalues of the surface Hill just used. The returned bar is the one
/// [`certify_ts_surface`] compared with the certification line, plus
/// `orbit_charge`: what the remaining residual of the orbit does to the rate,
/// the size of [`crate::Instanton::action_change`] and
/// [`OrbitResponse::charge`]. `None` leaves that part out and marks the
/// certificate incomplete.
///
/// # Errors
///
/// An orbit charge that is negative or not finite, and what
/// [`certify_ts_surface`] refuses.
pub fn certify_production_saddle(
    hill_gap: f64,
    noise_allowance: f64,
    refinement_err_u: &[f64],
    krylov_allowance: f64,
    beta: f64,
    pre_eigenvalues: &[f64],
    trained_eigenvalues: &[f64],
    saddle_error: f64,
    orbit_charge: Option<f64>,
) -> Result<(HillCertification, f64), SiError> {
    let (stale, _) = spectrum_log_2sinh(pre_eigenvalues, beta, 1)?;
    let (trained, _) = spectrum_log_2sinh(trained_eigenvalues, beta, 1)?;
    let (_certification, published) = certify_ts_surface(
        hill_gap,
        noise_allowance,
        refinement_err_u,
        krylov_allowance,
        stale,
        trained,
        saddle_error,
    )?;
    let Some(charge) = orbit_charge else {
        return Ok((HillCertification::Incomplete, published));
    };
    if !(charge.is_finite() && charge >= 0.0) {
        return Err(SiError::value(
            "the charge for the orbit residual is not a finite number above zero",
        ));
    }
    let grown = add_up(published, charge);
    if !grown.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok((certification_of(grown), grown))
}

/// Published ln κ bar: the Hill grid gap, every refinement `err_u`, and the
/// Krylov stop allowance `β σ / √m`. Each `err_u` from the active refinement
/// includes that center's `slope * σ / δ` force noise. Certified acceptance
/// still requires the sum to sit at or below
/// [`crate::hill::LN_KAPPA_CERTIFICATION_BAR`].
pub fn published_ln_kappa_bar(
    hill_gap: f64,
    refinement_err_u: &[f64],
    krylov_allowance: f64,
) -> Result<f64, SiError> {
    if !hill_gap.is_finite()
        || !krylov_allowance.is_finite()
        || refinement_err_u.iter().any(|v| !v.is_finite())
    {
        return Err(SiError::NonFiniteCurvature);
    }
    if hill_gap < 0.0 || krylov_allowance < 0.0 || refinement_err_u.iter().any(|v| *v < 0.0) {
        return Err(SiError::value(
            "published ln kappa bar has a negative contribution",
        ));
    }
    let mut published = hill_gap + krylov_allowance;
    for err_u in refinement_err_u {
        published += *err_u;
    }
    if !published.is_finite() {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(published)
}

/// Phase mode, plus the rigid motions of `motion`. An anchored cell removes
/// only the phase mode.
pub fn hill_n_remove(
    motion: crate::spectral::ExternalMotion,
    dof: usize,
) -> Result<usize, SiError> {
    if matches!(motion, crate::spectral::ExternalMotion::None) {
        return Ok(1);
    }
    let atoms = crate::spectral::cartesian_atoms(dof).ok_or_else(|| {
        SiError::value("Cartesian rigid modes require three coordinates per atom")
    })?;
    Ok(crate::spectral::rigid_modes(motion, atoms).with_phase())
}

/// A fully mobile periodic cell whose border removes only the phase mode
/// keeps each translational eigenvalue in the Hill product.
pub fn refuse_unbordered_mobile_cell(
    motion: crate::spectral::ExternalMotion,
    n_remove: usize,
    dof: usize,
) -> Result<(), SiError> {
    if !matches!(motion, crate::spectral::ExternalMotion::Periodic) {
        return Ok(());
    }
    let required = hill_n_remove(motion, dof)?;
    if n_remove < required {
        return Err(SiError::value(format!(
            "fully mobile periodic cell keeps a translational mode when n_remove is {n_remove} instead of {required}"
        )));
    }
    Ok(())
}

/// Orbit parameters for [`verified_hill_ratio`].
#[derive(Clone, Copy)]
pub struct HillVerifyOrbit<'a> {
    pub coeff: &'a [f64],
    /// First-order distance to the solution, [`crate::Instanton::correction`].
    pub correction: &'a [f64],
    pub k_count: usize,
    pub beta: f64,
    pub masses: &'a [f64],
    pub min_nq: usize,
    pub tol: f64,
    /// Rigid frame. [`crate::spectral::ExternalMotion::None`] removes only
    /// the phase mode. A fully mobile periodic cell also removes its
    /// translations.
    pub motion: crate::spectral::ExternalMotion,
}

/// What [`verified_hill_ratio`] measured.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct VerifiedHill {
    /// The ratio on the finer of the two grids that agree.
    pub ratio: HillRatio,
    /// Hessian products of every grid and of the orbit response.
    pub products: u64,
    /// Nodes of the finer grid.
    pub nodes: usize,
    /// Difference of the ratio between the two grids.
    pub grid_gap: f64,
    /// What the remaining residual of the orbit does to the determinant, the
    /// phase and the rotational factor.
    pub orbit_response: OrbitResponse,
}

fn validate_hill_ratio_fields(ratio: &HillRatio) -> Result<(), SiError> {
    if !ratio.log_ratio.is_finite()
        || !ratio.raw.is_finite()
        || !ratio.logdet_inst.is_finite()
        || !ratio.tail.is_finite()
        || !ratio.coupling.is_finite()
        || !ratio.third_order.is_finite()
        || ratio.dropped_abs.iter().any(|v| !v.is_finite())
        || ratio.mean_eigenvalues.iter().any(|v| !v.is_finite())
    {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(())
}

/// Evaluate the bordered Hill log-determinant ratio (`hill_log_ratio_bordered`)
/// at `nq` and `2 * nq`, doubling until both grids satisfy `n_negative_kept == 1`,
/// all ratio fields are finite, and adjacent grids agree within `tol`. The
/// finer grid then measures what the residual of the caller's orbit does to
/// the rate. Refuses bad Morse indices with `SiError::Index`.
pub fn verified_hill_ratio<P: Pes>(
    pes: &mut P,
    orbit: &HillVerifyOrbit<'_>,
    counter: &mut CallCounter,
) -> Result<VerifiedHill, SiError> {
    const MAX_HILL_NODES: usize = 1 << 14;
    let coeff = orbit.coeff;
    let k_count = orbit.k_count;
    let beta = orbit.beta;
    let masses = orbit.masses;
    let min_nq = orbit.min_nq;
    let tol = orbit.tol;
    let d = masses.len();
    if d == 0
        || k_count == 0
        || coeff.len() != k_count.saturating_mul(d)
        || orbit.correction.len() != coeff.len()
        || coeff.iter().chain(orbit.correction).any(|v| !v.is_finite())
        || masses.iter().any(|m| !m.is_finite() || *m <= 0.0)
        || !beta.is_finite()
        || beta <= 0.0
        || !min_nq.is_power_of_two()
        || min_nq < 8
        || !tol.is_finite()
        || tol <= 0.0
    {
        return Err(SiError::value(
            "verified_hill_ratio invalid orbit, masses, beta, grid, or tolerance",
        ));
    }
    let n_remove = hill_n_remove(orbit.motion, d)?;
    refuse_unbordered_mobile_cell(orbit.motion, n_remove, d)?;
    let mut nq = min_nq;
    let mut total_hvps = 0u64;

    let hill_orbit = HillOrbit {
        coeff,
        k_count,
        masses,
        beta,
        n_remove,
    };
    let eta = logdet_tolerance();
    let mut forces_checked = false;
    let mut eval_one = |pes: &mut P,
                        counter: &mut CallCounter,
                        total_hvps: &mut u64,
                        grid_nq: usize|
     -> Result<(HillRatio, Vec<f64>), SiError> {
        let (w, _) = fluctuation_samples(coeff, k_count, beta, masses, pes, counter, grid_nq)?;
        let products = ((grid_nq / 2 + 1) as u64)
            .checked_mul(d as u64)
            .ok_or_else(|| SiError::runtime("Hill product count overflowed"))?;
        *total_hvps = total_hvps
            .checked_add(products)
            .ok_or_else(|| SiError::runtime("HVP count overflowed"))?;
        let leak = translation_level(
            pes,
            &hill_orbit,
            &w,
            grid_nq,
            eta,
            counter,
            &mut forces_checked,
        )?;
        let ratio = hill_log_ratio_on_orbit(&hill_orbit, &w, grid_nq, None, true, eta, leak)?;
        validate_hill_ratio_fields(&ratio)?;
        if ratio.n_negative_kept != 1 {
            return Err(SiError::index(1, ratio.n_negative_kept));
        }
        Ok((ratio, w))
    };

    let mut coarse = loop {
        if nq > MAX_HILL_NODES {
            return Err(SiError::coarse("Hill grid exceeded MAX_HILL_NODES"));
        }
        match eval_one(pes, counter, &mut total_hvps, nq) {
            Ok((ratio, _)) => break ratio,
            Err(SiError::Coarse(_)) => {
                nq = nq
                    .checked_mul(2)
                    .ok_or_else(|| SiError::runtime("Hill grid size overflowed"))?;
            }
            Err(err) => return Err(err),
        }
    };

    loop {
        let fine_nq = nq
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("Hill grid size overflowed"))?;
        if fine_nq > MAX_HILL_NODES {
            return Err(SiError::coarse(
                "Hill grid doubling exceeded MAX_HILL_NODES",
            ));
        }
        match eval_one(pes, counter, &mut total_hvps, fine_nq) {
            Ok((fine, w)) => {
                let grid_gap = (fine.raw - coarse.raw).abs();
                if !grid_gap.is_finite() {
                    return Err(SiError::NonFiniteCurvature);
                }
                if grid_gap <= tol {
                    let response = orbit_response(
                        &hill_orbit,
                        orbit.correction,
                        &HillSamples {
                            w: &w,
                            nq: fine_nq,
                            modes: fine.modes,
                        },
                        grid_gap + tol,
                        pes,
                    )?;
                    return Ok(VerifiedHill {
                        ratio: fine,
                        products: total_hvps
                            .checked_add(response.products)
                            .ok_or_else(|| SiError::runtime("HVP count overflowed"))?,
                        nodes: fine_nq,
                        grid_gap,
                        orbit_response: response,
                    });
                }
                coarse = fine;
                nq = fine_nq;
            }
            Err(SiError::Coarse(_)) => {
                nq = fine_nq;
                coarse = loop {
                    if nq > MAX_HILL_NODES {
                        return Err(SiError::coarse("Hill grid exceeded MAX_HILL_NODES"));
                    }
                    match eval_one(pes, counter, &mut total_hvps, nq) {
                        Ok((ratio, _)) => break ratio,
                        Err(SiError::Coarse(_)) => {
                            nq = nq
                                .checked_mul(2)
                                .ok_or_else(|| SiError::runtime("Hill grid size overflowed"))?;
                        }
                        Err(err) => return Err(err),
                    }
                };
            }
            Err(err) => return Err(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::pes::DirectionalProduct;

    #[test]
    fn active_refine_refuses_non_finite_ratio() {
        assert!(matches!(
            measured_refine_ratio(f64::INFINITY),
            Err(SiError::NonFiniteCurvature)
        ));
        assert!(matches!(
            measured_refine_ratio(f64::NEG_INFINITY),
            Err(SiError::NonFiniteCurvature)
        ));
        assert!(matches!(
            measured_refine_ratio(f64::NAN),
            Err(SiError::NonFiniteCurvature)
        ));
        assert_eq!(measured_refine_ratio(1.0e-4).expect("finite bar"), 1.0e-4);
    }

    #[test]
    fn parse_worker_response_rejects_invalid_wall_and_non_finite() {
        let ok = "{\"energy_ev\":-153.5,\"forces_ev_a\":[0.1,-0.2,0.3],\"wall_s\":12.5}";
        let (e, f, w) = parse_worker_response(ok, 3).expect("valid response");
        assert_eq!(e, -153.5);
        assert_eq!(f, vec![0.1, -0.2, 0.3]);
        assert_eq!(w, 12.5);

        let neg_wall = "{\"energy_ev\":-153.5,\"forces_ev_a\":[0.1,-0.2,0.3],\"wall_s\":-0.1}";
        assert!(matches!(
            parse_worker_response(neg_wall, 3),
            Err(SiError::Runtime(ref msg)) if msg == "DFT worker returned invalid wall_s"
        ));

        let nan_wall = "{\"energy_ev\":-153.5,\"forces_ev_a\":[0.1,-0.2,0.3],\"wall_s\":NaN}";
        let nan_err = parse_worker_response(nan_wall, 3).expect_err("nan wall");
        assert_eq!(
            nan_err.to_string(),
            "DFT worker response is not valid JSON: expected value at line 1 column 59"
        );
        assert!(matches!(
            nan_err,
            SiError::Runtime(ref msg)
                if msg == "DFT worker response is not valid JSON: expected value at line 1 column 59"
        ));

        let inf_force = "{\"energy_ev\":-153.5,\"forces_ev_a\":[0.1,inf,0.3],\"wall_s\":1.0}";
        let inf_err = parse_worker_response(inf_force, 3).expect_err("inf force");
        assert_eq!(
            inf_err.to_string(),
            "DFT worker response is not valid JSON: expected value at line 1 column 40"
        );
        assert!(matches!(
            inf_err,
            SiError::Runtime(ref msg)
                if msg == "DFT worker response is not valid JSON: expected value at line 1 column 40"
        ));
    }

    #[test]
    fn parse_worker_response_accepts_energy_ev_last() {
        let line = "{\"forces_ev_a\":[0.1,-0.2,0.3],\"wall_s\":12.5,\"energy_ev\":-153.5}";
        let (energy, forces, wall) = parse_worker_response(line, 3).expect("energy_ev last");
        assert_eq!(energy, -153.5);
        assert_eq!(forces, vec![0.1, -0.2, 0.3]);
        assert_eq!(wall, 12.5);

        let missing = parse_worker_response("{\"forces_ev_a\":[0.1],\"wall_s\":1.0}", 1)
            .expect_err("missing energy_ev");
        assert!(matches!(
            missing,
            SiError::Runtime(ref msg)
                if msg
                    == "DFT worker response is not valid JSON: missing field `energy_ev` at line 1 column 34"
        ));

        let extra = "{\"energy_ev\":1.0,\"forces_ev_a\":[0.1,0.2,0.3,0.4],\"wall_s\":1.0}";
        let capped = parse_worker_response(extra, 3).expect_err("more forces than 3N");
        assert!(matches!(
            capped,
            SiError::Runtime(ref msg)
                if msg == "DFT worker returned more than 3 force components, expected 3"
        ));
    }

    #[test]
    fn curvature_slope_is_continuous_through_zero_at_100k() {
        let beta = 1.0 / (crate::spectral::KB_DEFAULT * 100.0);
        let mass = 2.0;
        let limit = beta * beta / (24.0 * mass);
        let at_zero = curvature_log_slope(0.0, mass, beta).expect("mean_c = 0");
        assert!((at_zero - limit).abs() <= 4.0 * f64::EPSILON * limit);

        let old = beta / (2.0 * mass);
        let factor = at_zero / old;
        assert!((factor - beta / 12.0).abs() <= 4.0 * f64::EPSILON * (beta / 12.0));

        for mean_c in [1.0e-20, -1.0e-20] {
            let slope = curvature_log_slope(mean_c, mass, beta).expect("small curvature");
            assert!(
                (slope - limit).abs() / limit < 1.0e-8,
                "mean_c={mean_c} slope={slope} limit={limit}"
            );
        }

        let omega = 3.0 / beta;
        let stiff = mass * omega * omega;
        let finite_difference = finite_difference_slope(stiff, mass, beta);
        let got = curvature_log_slope(stiff, mass, beta).expect("positive curvature");
        assert!(
            (got - finite_difference).abs() / finite_difference < 1.0e-6,
            "positive {got} vs {finite_difference}"
        );
        let soft = -stiff;
        let finite_difference = finite_difference_slope(soft, mass, beta);
        let got = curvature_log_slope(soft, mass, beta).expect("negative curvature");
        assert!(
            (got - finite_difference).abs() / finite_difference < 1.0e-6,
            "negative {got} vs {finite_difference}"
        );

        assert!(matches!(
            curvature_log_slope(f64::NAN, mass, beta),
            Err(SiError::NonFiniteCurvature)
        ));
        assert!(matches!(
            curvature_log_slope(0.0, 0.0, beta),
            Err(SiError::NonFiniteCurvature)
        ));
        assert!(matches!(
            curvature_log_slope(0.0, mass, f64::INFINITY),
            Err(SiError::NonFiniteCurvature)
        ));
    }

    fn finite_difference_slope(mean_c: f64, mass: f64, beta: f64) -> f64 {
        let phi = |kappa: f64| {
            let omega = (kappa.abs() / mass).sqrt();
            let arg = 0.5 * beta * omega;
            if kappa > 0.0 {
                arg - (2.0_f64).ln() - arg.ln() + (-(-2.0 * arg).exp_m1()).ln()
            } else {
                (arg.sin().abs() / arg).ln()
            }
        };
        let step = mean_c.abs() * 1.0e-4;
        ((phi(mean_c + step) - phi(mean_c - step)) / (2.0 * step)).abs()
    }

    #[test]
    fn worker_socket_poll_times_out_and_reports_the_variant() {
        let dir = std::env::temp_dir().join(format!("si-dft-sock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("socket dir");
        let missing = dir.join("missing.sock");
        let _ = std::fs::remove_file(&missing);
        let mut child = Command::new("sleep").arg("30").spawn().expect("sleep");
        let err = poll_worker_socket(&mut child, &missing, Duration::from_millis(200))
            .expect_err("missing socket");
        assert!(matches!(err, SiError::DftSocketTimeout { waited_ms: 200 }));
        assert!(child.try_wait().expect("reap").is_some());

        let mut exited = Command::new("true").spawn().expect("true");
        let err = poll_worker_socket(&mut exited, &missing, Duration::from_secs(2))
            .expect_err("exited worker");
        let exited_msg = format!(
            "DFT worker exited with exit status: 0 before opening {}",
            missing.display()
        );
        assert!(matches!(err, SiError::Runtime(ref msg) if msg == &exited_msg));

        let ready = dir.join("ready.sock");
        let _ = std::fs::remove_file(&ready);
        let ready_word = shell_single_quote(ready.to_str().expect("utf-8"));
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(format!("sleep 0.05; : > {ready_word}"))
            .spawn()
            .expect("touch");
        poll_worker_socket(&mut child, &ready, Duration::from_secs(2)).expect("socket appeared");
        let _ = child.wait();
        let _ = std::fs::remove_file(&ready);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn socket_path_with_space_and_semicolon_is_not_split_or_injected() {
        let pwned = std::env::temp_dir().join(format!("si-dft-pwned-{}", std::process::id()));
        let _ = std::fs::remove_file(&pwned);
        let dir = std::env::temp_dir().join(format!("si-dft-quote-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("quote dir");
        let sock = dir.join(format!("sock 'name; touch {}", pwned.display()));
        let err = match DftPes::spawn_command(": > {SOCK}", &sock, one_mobile_layout(), None) {
            Err(err) => err,
            Ok(_pes) => panic!("a regular file is not a socket"),
        };
        assert!(
            !matches!(err, SiError::DftSocketTimeout { .. }),
            "the shell command did not create the path: {err}"
        );
        assert!(sock.is_file(), "the path was split: {err}");
        assert!(!pwned.exists(), "the semicolon ran as a command: {err}");
        let _ = std::fs::remove_file(&sock);
        let _ = std::fs::remove_file(&pwned);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn a_silent_worker_times_out_on_the_response_read() {
        use std::io::Read;
        use std::os::unix::net::UnixListener;

        let dir = std::env::temp_dir().join(format!("si-dft-silent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("silent dir");
        let sock = dir.join("silent.sock");
        let listener = UnixListener::bind(&sock).expect("bind");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.read(&mut buf);
        });
        let started = Instant::now();
        let mut pes = DftPes::connect_with_child(
            None,
            None,
            &sock,
            one_mobile_layout(),
            None,
            Duration::from_millis(200),
        )
        .expect("connect");
        let err = pes
            .try_evaluate(&[0.0, 0.0, 0.0], 1, 3, 1)
            .expect_err("silent worker");
        assert!(matches!(err, SiError::DftSocketTimeout { waited_ms: 200 }));
        drop(pes);
        server.join().expect("server");
        assert!(started.elapsed() < Duration::from_secs(5));
        let _ = std::fs::remove_file(&sock);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn huge_finite_dft_energies_pass_try_evaluate() {
        let mut pes = DftPes::from_callback(
            one_mobile_layout(),
            Box::new(|x: &[f64]| {
                let energy = if x[0] == 0.0 { 1.0e308 } else { -1.0e308 };
                Ok((energy, vec![0.0; x.len()]))
            }),
        );
        let high = pes.try_evaluate(&[0.0, 0.0, 0.0], 1, 3, 1).expect("1e308");
        let low = pes.try_evaluate(&[1.0, 0.0, 0.0], 1, 3, 1).expect("-1e308");
        assert_eq!(high.energy, vec![1.0e308]);
        assert_eq!(low.energy, vec![-1.0e308]);
    }

    #[test]
    fn a_worker_line_without_a_newline_is_refused_at_the_cap() {
        let short = b"{\"energy_ev\":1.0}\n";
        let mut short_in: &[u8] = short;
        let got = read_worker_line(&mut short_in, DFT_WORKER_LINE_MAX, 1).expect("short line");
        assert_eq!(got, "{\"energy_ev\":1.0}\n");

        let over = vec![b'x'; DFT_WORKER_LINE_MAX];
        let mut over_in: &[u8] = &over;
        let err = read_worker_line(&mut over_in, DFT_WORKER_LINE_MAX, 1)
            .expect_err("no newline inside the cap");
        assert!(matches!(
            err,
            SiError::DftResponseTooLong {
                limit: DFT_WORKER_LINE_MAX
            }
        ));
    }

    #[test]
    fn reactant_translations_are_not_in_the_rate_when_the_count_matches() {
        let beta = 1000.0;
        let eigenvalues = [1.0e-8, 1.0e-8, 1.0e-8, 1.0, 1.0, 1.0];
        let (naive, _) = spectrum_log_2sinh(&eigenvalues, beta, 0).expect("naive sum");
        let corrected = reactant_log_2sinh(&eigenvalues, beta, 3).expect("three translations");
        let shift = naive - corrected;
        assert!(
            (shift - (-6.906505383132272)).abs() < 1.0e-12,
            "shift {shift}"
        );
        let mismatch = reactant_log_2sinh(&eigenvalues, beta, 2).expect_err("count");
        assert!(matches!(
            mismatch,
            SiError::ReactantRigidCount {
                near_zero: 3,
                rigid: 2
            }
        ));
        let one = [1.0e-8, 1.0, 1.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            reactant_log_2sinh(&one, beta, 3),
            Err(SiError::ReactantRigidCount {
                near_zero: 1,
                rigid: 3
            })
        ));
    }

    #[test]
    fn a_stale_ts_product_is_not_certified_on_the_trained_hill_surface() {
        let beta = 3157.75;
        let stale_eigs = [-1.0, 1.0e-4];
        let trained_eigs = [-1.0, 1.21e-4];
        let (stale, _) = spectrum_log_2sinh(&stale_eigs, beta, 1).expect("stale");
        let (trained, _) = spectrum_log_2sinh(&trained_eigs, beta, 1).expect("trained");
        let shift = trained - stale;
        assert!((shift - 1.578875).abs() < 1.0e-9, "{shift}");
        let ln_kappa = ln_kappa_from_ts_product(0.0, 0.0, trained, 0.0).expect("corrected");
        assert!((ln_kappa - stale - 1.578875).abs() < 1.0e-9);
        let allowance = crate::hill::action_tolerance();
        let err_u = [0.0, 0.0, 0.0];
        assert!(matches!(
            certify_hill_gap(0.0, allowance).expect("gap alone"),
            HillCertification::Certified
        ));
        let split = certify_ts_surface(0.0, allowance, &err_u, allowance, stale, trained, 0.5);
        assert!(matches!(
            split,
            Err(SiError::InconsistentTsProduct { shift }) if (shift - 1.578875).abs() < 1.0e-9
        ));
        // Equal products are one surface. Production passes the pre-orbit
        // spectrum and the trained spectrum, not this pair.
        let (same, published) =
            certify_ts_surface(0.0, allowance, &err_u, allowance, trained, trained, 0.0)
                .expect("one surface");
        assert!(same.accepted());
        let bare = published_ln_kappa_bar(0.0, &err_u, allowance).expect("no shift");
        assert_eq!(published, bare);
    }

    #[test]
    fn production_saddle_certification_counts_the_pretraining_shift() {
        let beta = 3157.75;
        let pre = [-1.0, 1.0e-4];
        let trained = [-1.0, 1.21e-4];
        let err_u = [0.0, 0.0, 0.0];
        let allowance = crate::hill::action_tolerance();
        let bare = published_ln_kappa_bar(0.0, &err_u, allowance).expect("bar without the shift");
        assert!((bare - 5.0e-8).abs() <= 1.0e-18, "{bare}");
        let split = certify_production_saddle(
            0.0,
            allowance,
            &err_u,
            allowance,
            beta,
            &pre,
            &trained,
            1.5,
            Some(0.0),
        );
        assert!(matches!(
            split,
            Err(SiError::InconsistentTsProduct { shift }) if (shift - 1.578875).abs() < 1.0e-9
        ));

        // The same shift is what more forces can do where so much was open before.
        let (cert, published) = certify_production_saddle(
            0.0,
            allowance,
            &err_u,
            allowance,
            beta,
            &pre,
            &trained,
            1.6,
            Some(0.0),
        )
        .expect("inside the error of the saddle");
        assert_eq!(cert, HillCertification::SurrogateNoiseLimited);
        assert!((published - bare - 1.578875).abs() < 1.0e-9, "{published}");

        let nudged = [-1.0, 1.0e-4 + 1.27e-14];
        let (stale, _) = spectrum_log_2sinh(&pre, beta, 1).expect("pre");
        let (live, _) = spectrum_log_2sinh(&nudged, beta, 1).expect("nudged");
        let shift = live - stale;
        assert!(shift > 0.0 && shift < 1.0e-6, "{shift}");
        let krylov = 1.0e-8;
        let (cert, published) = certify_production_saddle(
            0.0,
            crate::hill::LN_KAPPA_CERTIFICATION_BAR,
            &err_u,
            krylov,
            beta,
            &pre,
            &nudged,
            1.0e-6,
            Some(0.0),
        )
        .expect("tiny shift");
        assert!(cert.accepted());
        assert_eq!(cert.status(), "certified");
        let bare_tiny = published_ln_kappa_bar(0.0, &err_u, krylov).expect("bare tiny");
        assert!((published - (bare_tiny + shift)).abs() <= 1.0e-18);
        assert!(published <= crate::hill::LN_KAPPA_CERTIFICATION_BAR);
    }

    #[test]
    fn sub_angstrom_cell_groups_shells_and_handles_generic_species() {
        // Generic Pd/D species inside a 0.2 A box:
        // cell_scale_a = 0.1 A -> tol = 6e-6 * 0.1 = 6e-7 A, so 2e-5 A separates two shells!
        let box_a = [0.2, 0.2, 0.2];
        let angles_deg = [90.0, 90.0, 90.0];
        let symbols = vec![
            "D".to_string(),
            "Pd".to_string(),
            "Pd".to_string(),
            "Pd".to_string(),
            "Pd".to_string(),
        ];
        let fixed = vec![false, true, true, true, true];
        let masses_amu = vec![2.0141, 106.42, 106.42, 106.42, 106.42];
        let atomic_nrs = vec![1, 46, 46, 46, 46];
        let pos = vec![
            0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.05002, 0.0, 0.0, 0.08, 0.0, 0.0, 0.09, 0.0, 0.0,
        ];
        let frame = CrystalFrame {
            box_a,
            angles_deg,
            symbols: &symbols,
            fixed: &fixed,
            masses_amu: &masses_amu,
            atomic_nrs: &atomic_nrs,
            positions_a: &pos,
        };
        let layout_2 = CrystalLayout::from_reference(frame, None, Some(2))
            .expect("sub-Angstrom 2-shell layout");
        assert_eq!(layout_2.gp_anchor_atoms, vec![1, 2]);
        assert_eq!(layout_2.atom_types, vec![0, 1, 1]);

        let layout_all =
            CrystalLayout::from_reference(frame, None, None).expect("all-shell layout");
        assert_eq!(layout_all.gp_anchor_atoms, vec![1, 2, 3, 4]);

        // Cross-file validation rejects symbol, fixed-mask, and cell mismatches.
        let mut bad_syms = symbols.clone();
        bad_syms[1] = "Pt".to_string();
        let bad_frame = CrystalFrame {
            symbols: &bad_syms,
            ..frame
        };
        let symbol_err =
            validate_consistent_frames(&[frame, bad_frame]).expect_err("symbol mismatch");
        assert!(matches!(
            symbol_err,
            SiError::Value(ref msg)
                if msg == "crystal frame 1 symbol list differs from reference frame"
        ));

        let bad_fixed = vec![false, false, true, true, true];
        let fixed_err = validate_consistent_frames(&[
            frame,
            CrystalFrame {
                fixed: &bad_fixed,
                ..frame
            },
        ])
        .expect_err("fixed mask");
        assert!(matches!(
            fixed_err,
            SiError::Value(ref msg)
                if msg == "crystal frame 1 fixed mask differs from reference frame"
        ));

        let box_err = validate_consistent_frames(&[
            frame,
            CrystalFrame {
                box_a: [0.25, 0.2, 0.2],
                ..frame
            },
        ])
        .expect_err("box");
        assert!(matches!(
            box_err,
            SiError::Value(ref msg)
                if msg == "crystal frame 1 box side 0 differs from reference"
        ));
    }

    struct BadIndexPes;
    impl Pes for BadIndexPes {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let energy = vec![0.0; n_geom];
            let gradient = if deriv >= 1 {
                Some(vec![0.0; n_geom * n_dof])
            } else {
                None
            };
            let _ = xs;
            PesDeriv {
                energy,
                gradient,
                hessian: None,
            }
        }

        fn directional(&mut self, _x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            // Purely positive harmonic stiffness along every coordinate -> n_negative_kept == 0 != 1.
            Ok(DirectionalProduct::quadratic(
                v.iter().map(|c| 10.0 * c).collect(),
                1,
                10.0,
            ))
        }
    }

    #[test]
    fn verified_hill_ratio_refuses_non_unit_morse_index_and_bad_inputs() {
        let mut pes = BadIndexPes;
        let coeff = [0.0, 0.3];
        let masses = [1822.8885];
        let beta = 1000.0;
        let mut counter = CallCounter::default();
        let orbit = HillVerifyOrbit {
            coeff: &coeff,
            correction: &[0.0, 0.0],
            k_count: 2,
            beta,
            masses: &masses,
            min_nq: 32,
            tol: 1e-4,
            motion: crate::spectral::ExternalMotion::None,
        };
        let err = verified_hill_ratio(&mut pes, &orbit, &mut counter)
            .expect_err("positive harmonic surface has n_negative_kept = 0 != 1");
        assert!(matches!(
            err,
            SiError::Index {
                expected: 1,
                found: 0,
                ..
            }
        ));

        // Input validation checks: non-positive beta, NaN coeff, bad k_count, non-positive mass.
        let invalid = "verified_hill_ratio invalid orbit, masses, beta, grid, or tolerance";
        let beta_err = verified_hill_ratio(
            &mut pes,
            &HillVerifyOrbit { beta: 0.0, ..orbit },
            &mut counter,
        )
        .expect_err("beta");
        assert!(matches!(beta_err, SiError::Value(ref msg) if msg == invalid));
        let coeff_err = verified_hill_ratio(
            &mut pes,
            &HillVerifyOrbit {
                coeff: &[0.0, f64::NAN],
                ..orbit
            },
            &mut counter,
        )
        .expect_err("coeff");
        assert!(matches!(coeff_err, SiError::Value(ref msg) if msg == invalid));
        let count_err = verified_hill_ratio(
            &mut pes,
            &HillVerifyOrbit {
                k_count: 0,
                ..orbit
            },
            &mut counter,
        )
        .expect_err("k_count");
        assert!(matches!(count_err, SiError::Value(ref msg) if msg == invalid));
        let mass_err = verified_hill_ratio(
            &mut pes,
            &HillVerifyOrbit {
                masses: &[0.0],
                ..orbit
            },
            &mut counter,
        )
        .expect_err("mass");
        assert!(matches!(mass_err, SiError::Value(ref msg) if msg == invalid));
    }

    fn one_mobile_layout() -> CrystalLayout {
        let symbols = vec!["H".to_string()];
        let fixed = vec![false];
        let masses_amu = vec![1.007825];
        let atomic_nrs = vec![1];
        let positions_a = vec![0.0, 0.0, 0.0];
        let frame = CrystalFrame {
            box_a: [10.0, 10.0, 10.0],
            angles_deg: [90.0, 90.0, 90.0],
            symbols: &symbols,
            fixed: &fixed,
            masses_amu: &masses_amu,
            atomic_nrs: &atomic_nrs,
            positions_a: &positions_a,
        };
        CrystalLayout::from_reference(frame, None, None).expect("one mobile atom")
    }

    #[test]
    fn refused_dft_callback_is_not_a_zero_surface() {
        let layout = one_mobile_layout();
        let mut pes = DftPes::from_callback(
            layout,
            Box::new(|_x: &[f64]| Err(SiError::runtime("DFT worker refused the geometry"))),
        );
        let err = pes
            .try_evaluate(&[0.1, -0.2, 0.3], 1, 3, 1)
            .expect_err("refused callback");
        assert!(err.to_string().contains("DFT worker refused the geometry"));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let layout = one_mobile_layout();
            let mut pes = DftPes::from_callback(
                layout,
                Box::new(|_x: &[f64]| Err(SiError::runtime("DFT worker refused the geometry"))),
            );
            pes.evaluate(&[0.1, -0.2, 0.3], 1, 3, 1);
        }));
        assert!(
            panicked.is_err(),
            "evaluate must not return the zero placeholder"
        );

        let layout = one_mobile_layout();
        let mut stationary =
            DftPes::from_callback(layout, Box::new(|x: &[f64]| Ok((0.5, vec![0.0; x.len()]))));
        let batch = stationary
            .try_evaluate(&[0.0, 0.0, 0.0], 1, 3, 1)
            .expect("a finite zero gradient is a stationary sample");
        assert_eq!(batch.energy, vec![0.5]);
        assert_eq!(batch.gradient.as_deref(), Some(&[0.0, 0.0, 0.0][..]));
    }

    struct ZeroOnEvaluate;
    impl Pes for ZeroOnEvaluate {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let _ = (xs, deriv);
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: Some(vec![0.0; n_geom * n_dof]),
                hessian: None,
            }
        }

        fn try_evaluate(
            &mut self,
            _xs: &[f64],
            _n_geom: usize,
            _n_dof: usize,
            _deriv: u8,
        ) -> Result<PesDeriv, SiError> {
            Err(SiError::runtime("DFT worker refused the geometry"))
        }
    }

    #[test]
    fn orbit_residual_does_not_read_a_refused_zero_batch() {
        let mut pes = ZeroOnEvaluate;
        let mut counter = CallCounter::default();
        let coeff = [0.0, 0.1];
        let masses = [1.0];
        let residual = crate::galerkin::galerkin_cc(
            &coeff,
            2,
            10.0,
            &masses,
            &mut pes,
            &mut counter,
            false,
            8,
        );
        let err = match residual {
            Ok(_) => panic!("Newton residual accepted a refused batch"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("DFT worker refused the geometry"));
        let action =
            crate::galerkin::potential_integral(&coeff, 2, 10.0, &mut pes, &mut counter, 0.0, 8);
        let err = match action {
            Ok(_) => panic!("action integral accepted a refused batch"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("DFT worker refused the geometry"));
    }

    #[test]
    fn predictive_variance_refuses_roundoff_negative() {
        assert!(crate::pes::predictive_variance_is_usable(0.0));
        assert!(crate::pes::predictive_variance_is_usable(1.0e-18));
        assert!(!crate::pes::predictive_variance_is_usable(-f64::EPSILON));
        assert!(!crate::pes::predictive_variance_is_usable(
            -16.0 * f64::EPSILON
        ));
        assert!(!crate::pes::predictive_variance_is_usable(-1.0));
        assert!(!crate::pes::predictive_variance_is_usable(f64::NAN));
        assert!(!crate::pes::predictive_variance_is_usable(f64::INFINITY));
        assert!(!crate::pes::predictive_variance_is_usable(
            f64::NEG_INFINITY
        ));
    }

    #[test]
    fn unsettled_refine_is_a_typed_refusal() {
        let err = settled_refine_ratio(false, 1.5, 4, 2).expect_err("unsettled");
        match err {
            SiError::UnsettledCurvature {
                worst_ratio,
                passes_run,
                probes_added,
            } => {
                assert_eq!(worst_ratio, 1.5);
                assert_eq!(passes_run, 4);
                assert_eq!(probes_added, 2);
            }
            other => panic!("expected UnsettledCurvature, got {other}"),
        }
        assert!(matches!(
            settled_refine_ratio(false, f64::NAN, 1, 0),
            Err(SiError::NonFiniteCurvature)
        ));
        assert_eq!(settled_refine_ratio(true, 0.2, 1, 0).expect("settled"), 0.2);
    }

    #[test]
    fn noise_limited_hill_gap_is_not_certified_acceptance() {
        let gradient_noise = 1.94469e-4;
        let beta = 1.0 / (crate::KB_DEFAULT * 100.0);
        let noise_floor = beta * gradient_noise / AMU_TO_AU.sqrt();
        let allowance = crate::hill::action_tolerance() + noise_floor;
        let bar = crate::hill::LN_KAPPA_CERTIFICATION_BAR;
        assert!(allowance > bar);
        let loose = certify_hill_gap(allowance, allowance).expect("inside the noise allowance");
        assert_eq!(loose, HillCertification::SurrogateNoiseLimited);
        assert!(!loose.accepted());
        assert_eq!(loose.status(), "surrogate-noise-limited");
        let tight = certify_hill_gap(bar, allowance).expect("on the certification bar");
        assert!(tight.accepted());
        assert_eq!(tight.status(), "certified");
        assert!(matches!(
            certify_hill_gap(allowance + allowance, allowance),
            Err(SiError::Runtime(ref msg))
                if msg == "Hill grid gap exceeds the surrogate noise allowance"
        ));
        let tiny = crate::hill::action_tolerance();
        assert!(tiny < bar);
        assert!(matches!(
            certify_hill_gap(bar, tiny),
            Err(SiError::Runtime(ref msg))
                if msg == "Hill grid gap exceeds the surrogate noise allowance"
        ));
        assert!(certify_hill_gap(tiny, tiny)
            .expect("tight allowance")
            .accepted());
        assert!(matches!(
            certify_hill_gap(f64::NAN, allowance),
            Err(SiError::NonFiniteCurvature)
        ));
    }

    #[test]
    fn spectrum_log_2sinh_refuses_non_finite_beta_and_skipped_eigenvalues() {
        assert!(matches!(
            spectrum_log_2sinh(&[-1.0], f64::NAN, 1),
            Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("beta")
            })
        ));
        assert!(matches!(
            spectrum_log_2sinh(&[f64::NEG_INFINITY], 1.0, 1),
            Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("skipped eigenvalue")
            })
        ));
        assert!(matches!(
            spectrum_log_2sinh(&[1.0, -1.0], 1.0, 1),
            Err(SiError::Value(ref msg)) if msg == "skipped eigenvalue has the wrong sign"
        ));
        let beta = 3157.75;
        let (cold, _) = spectrum_log_2sinh(&[1.0e-4], beta, 0).expect("lambda 1e-4");
        let (moved, _) = spectrum_log_2sinh(&[1.21e-4], beta, 0).expect("lambda 1.21e-4");
        let shift = moved - cold;
        assert!((shift - 1.578875).abs() < 1.0e-9, "{shift}");
        assert!(shift > crate::hill::LN_KAPPA_CERTIFICATION_BAR);
    }

    #[test]
    fn proton_refinement_plus_krylov_allowance_is_not_certified() {
        let mass = 1822.8885;
        let gradient_noise = 1.94469e-4;
        let delta_step = 1.0;
        let beta = 1.0 / (crate::KB_DEFAULT * 100.0);
        let slope = curvature_log_slope(0.0, mass, beta).expect("mean_c = 0");
        let err_u = slope * (gradient_noise / delta_step);
        let krylov = crate::hill::action_tolerance() + beta * gradient_noise / mass.sqrt();
        let hill_gap = 0.0;
        let published = published_ln_kappa_bar(hill_gap, &[err_u], krylov).expect("sum");
        assert!((err_u - 4.43e-2).abs() < 5.0e-4, "err_u {err_u}");
        assert!((krylov - 1.44e-2).abs() < 5.0e-4, "krylov {krylov}");
        assert!((published - 5.9e-2).abs() < 1.0e-3, "published {published}");
        assert!(published > crate::hill::LN_KAPPA_CERTIFICATION_BAR);
        let (cert, bar) =
            certify_ts_surface(hill_gap, krylov, &[err_u], krylov, 0.0, 0.0, 0.0).expect("a bar");
        assert_eq!(cert, HillCertification::SurrogateNoiseLimited);
        assert_eq!(bar, published);
        // The gap of the grids has the allowance to itself.
        let err = certify_ts_surface(krylov + krylov, krylov, &[err_u], krylov, 0.0, 0.0, 0.0)
            .expect_err("the grids disagree");
        assert!(matches!(
            err,
            SiError::Runtime(ref msg)
                if msg == "Hill grid gap exceeds the surrogate noise allowance"
        ));
    }

    #[test]
    fn proton_force_noise_in_the_published_bar_is_not_certified() {
        let mass = 1822.8885;
        let sigma = 1.0816637158050408e-6;
        let beta = 1.0 / (crate::KB_DEFAULT * 100.0);
        let delta = probe_displacement_bohr(sigma, 4.0, 0.02).expect("displacement");
        assert!((delta - 0.04160123).abs() < 1.0e-8, "{delta}");
        let slope = curvature_log_slope(0.0, mass, beta).expect("mean_c = 0");
        let force = hill_force_noise(slope, sigma, delta).expect("slope * sigma / delta");
        assert!((force - 5.926e-3).abs() < 1.0e-6, "{force}");
        let krylov = crate::hill::action_tolerance() + beta * sigma / mass.sqrt();
        let eigenvalues = [-1.0, 1.0e-4];
        let bare = certify_production_saddle(
            0.0,
            krylov,
            &[0.0],
            krylov,
            beta,
            &eigenvalues,
            &eigenvalues,
            0.0,
            Some(0.0),
        )
        .expect("gap 0 and err_u 0");
        assert_eq!(bare.0, HillCertification::Certified);
        assert!(bare.0.accepted());
        let published = published_ln_kappa_bar(0.0, &[force], krylov).expect("sum");
        assert!((published - (force + krylov)).abs() <= 1.0e-18);
        assert!(published > crate::hill::LN_KAPPA_CERTIFICATION_BAR);
        assert!(published > krylov);
        let (cert, bar) = certify_production_saddle(
            0.0,
            krylov,
            &[force],
            krylov,
            beta,
            &eigenvalues,
            &eigenvalues,
            0.0,
            Some(0.0),
        )
        .expect("a bar above the allowance is no refusal");
        assert_eq!(cert, HillCertification::SurrogateNoiseLimited);
        assert_eq!(bar, published);
    }

    #[test]
    fn probe_displacement_is_the_square_root_of_a_length_squared() {
        let delta = probe_displacement_bohr(1.0e-4, 4.0, 0.02).expect("displacement");
        let kappa = (2.0 * 0.02) / (4.0 * 4.0);
        let length_sq: f64 = 1.0e-4 * 4.0 / kappa;
        assert_eq!(delta, length_sq.sqrt());
        assert!((delta - 0.4).abs() < 1.0e-12, "{delta}");
        assert!((length_sq.powf(1.0 / 3.0) - 0.5428835233189814).abs() < 1.0e-12);
        assert!((delta - length_sq.powf(1.0 / 3.0)).abs() > 0.1);
    }

    #[test]
    fn fully_mobile_periodic_cell_derives_the_rigid_border_or_refuses_phase_only() {
        let motion = crate::spectral::cell_motion(2, 2).expect("two mobile atoms");
        assert_eq!(motion, crate::spectral::ExternalMotion::Periodic);
        assert_eq!(crate::spectral::rigid_modes(motion, 2).with_phase(), 4);
        assert_eq!(hill_n_remove(motion, 6).expect("border"), 4);
        let eigenvalues: [f64; 6] = [-0.2, 1.0e-10, 1.0e-10, 1.0e-10, 0.4, 0.5];
        let mut ordered = eigenvalues;
        ordered.sort_by(|a, b| a.total_cmp(b));
        let kept_if_phase_only = &ordered[1..];
        assert!(kept_if_phase_only.contains(&1.0e-10));
        let kept_if_rigid = &ordered[4..];
        assert!(!kept_if_rigid.contains(&1.0e-10));
        let err = refuse_unbordered_mobile_cell(motion, 1, 6).expect_err("phase only");
        assert!(matches!(
            err,
            SiError::Value(ref msg)
                if msg == "fully mobile periodic cell keeps a translational mode when n_remove is 1 instead of 4"
        ));
        assert!(refuse_unbordered_mobile_cell(motion, 4, 6).is_ok());
        assert!(refuse_unbordered_mobile_cell(crate::spectral::ExternalMotion::None, 1, 6).is_ok());
    }

    /// The charge is larger than the Hill gap, the refinement and the Krylov
    /// allowance, and the published bar grows by it.
    #[test]
    fn the_charge_for_the_orbit_is_a_part_of_the_published_bar() {
        let beta = 1.0;
        let eigenvalues = [-1.0, 1.0];
        let gap = 0.25;
        let err_u = [0.25];
        let krylov = 0.25;
        let allowance = 4.0;
        let charge = 1.0_f64;
        assert!(charge > gap && charge > err_u[0] && charge > krylov);
        let (_, bare) = certify_production_saddle(
            gap,
            allowance,
            &err_u,
            krylov,
            beta,
            &eigenvalues,
            &eigenvalues,
            0.0,
            Some(0.0),
        )
        .expect("bar without the orbit");
        let (cert, published) = certify_production_saddle(
            gap,
            allowance,
            &err_u,
            krylov,
            beta,
            &eigenvalues,
            &eigenvalues,
            0.0,
            Some(charge),
        )
        .expect("bar with the orbit");
        assert_eq!((published - bare).to_bits(), charge.to_bits());
        assert!(!cert.accepted());
        let missing = certify_production_saddle(
            gap,
            allowance,
            &err_u,
            krylov,
            beta,
            &eigenvalues,
            &eigenvalues,
            0.0,
            None,
        )
        .expect("no residual");
        assert_eq!(missing.0, HillCertification::Incomplete);
        assert_eq!(missing.1.to_bits(), bare.to_bits());
        assert!(!missing.0.accepted());
    }

    #[test]
    fn a_charge_for_the_orbit_that_is_no_size_is_refused() {
        for charge in [f64::NAN, f64::INFINITY, -1.0] {
            let err = certify_production_saddle(
                0.0,
                1.0,
                &[0.0],
                0.0,
                1.0,
                &[-1.0, 1.0],
                &[-1.0, 1.0],
                0.0,
                Some(charge),
            )
            .expect_err("certificate");
            assert_eq!(
                err.to_string(),
                "the charge for the orbit residual is not a finite number above zero"
            );
        }
    }

    /// The rate on the solution less the rate on a moved orbit, against the
    /// change and the charge the moved orbit carries.
    #[test]
    fn the_charge_covers_the_rate_of_a_moved_orbit() {
        let motion = crate::spectral::ExternalMotion::None;
        let beta = 1.0 / (crate::KB_DEFAULT * 300.0);
        let masses = crate::coupled_masses();
        let solved = crate::solve_orbit(
            &crate::OrbitSeed::Saddle {
                x_ts: &[0.0, 0.0],
                rayleigh: -0.16,
                mode: &[1.0, 0.0],
            },
            &crate::OrbitFrame {
                masses: &masses,
                motion,
            },
            1.0,
            beta,
            &mut crate::CoupledWell::new(1.0),
            &mut CallCounter::default(),
            crate::action_tolerance(),
        )
        .expect("coupled well orbit");
        let (k_count, d) = (solved.k_count, solved.n_dof);
        let rate = |coeff: &[f64]| {
            let mut well = crate::CoupledWell::new(1.0);
            let mut counter = CallCounter::default();
            let at = crate::orbit::linearize_orbit(
                coeff,
                k_count,
                beta,
                &masses,
                motion,
                &mut well,
                &mut counter,
                true,
            )
            .expect("linearization");
            let verified = verified_hill_ratio(
                &mut well,
                &HillVerifyOrbit {
                    coeff,
                    correction: &at.correction,
                    k_count,
                    beta,
                    masses: &masses,
                    min_nq: 256,
                    tol: 1e-6,
                    motion,
                },
                &mut counter,
            )
            .expect("Hill ratio");
            let (kinetic, weight) =
                crate::spectral::kinetic_integrals(coeff, k_count, d, beta, &masses);
            let potential = crate::galerkin::potential_integral(
                coeff,
                k_count,
                beta,
                &mut well,
                &mut counter,
                1.0,
                crate::galerkin::dealias_m(k_count),
            )
            .expect("potential part");
            let phase = crate::spectral::thermal_phase(weight).expect("phase");
            let ln_rate = verified.ratio.raw + phase - kinetic - potential;
            (ln_rate, at.action_change, verified.orbit_response)
        };
        let (settled, at_rest, rest) = rate(&solved.coeff);
        let rest = at_rest.abs() + rest.charge();
        assert!(rest < 1e-6, "{rest:e}");
        let moved: Vec<f64> = solved
            .coeff
            .iter()
            .enumerate()
            .map(|(i, c)| c + 1e-3 * (0.7 * i as f64).cos() / (1.0 + i as f64))
            .collect();
        let (off, action, response) = rate(&moved);
        let change = settled - off;
        let predicted = response.determinant + response.phase - action;
        let charge = action.abs() + response.charge();
        assert!(change.abs() > 100.0 * rest, "{change:e} against {rest:e}");
        assert!(
            (change - predicted).abs() < 0.1 * change.abs(),
            "{change:e} against {predicted:e}: {response:?}"
        );
        assert!(change.abs() <= charge, "{change:e} against {charge:e}");
        assert!(response.products > 0);
    }

    #[test]
    fn the_next_pair_goes_past_the_farthest_one_along_its_direction() {
        let (c, s) = (0.1_f64.cos(), 0.1_f64.sin());
        // The first pair along the first axis was nearer to the second one.
        let bought = [
            (vec![s, c, 0.0], 1),
            (vec![1.0, 0.0, 0.0], 2),
            (vec![0.0, 1.0, 0.0], 2),
        ];
        // Columns: the second axis first, the third one, then the first one with its sign
        // turned, all a little off.
        let axes = [-s, 0.0, -c, c, 0.0, -s, 0.0, 1.0, 0.0];
        assert_eq!(
            [0, 1, 2].map(|axis| next_reach(&bought, &axes, axis)),
            [3, 1, 3]
        );
        assert_eq!(next_reach(&[], &axes, 0), 1);
    }
}
