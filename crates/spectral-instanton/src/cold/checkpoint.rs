//! Sealed cold-ladder checkpoint, SICD version 19.
//!
//! This file is the prefix checkpoint for versions 2, 11, 13, 15, 17
//! and 19. Version 2 resumes on Chirp with a zero amplitude, in the ladder header
//! and in each rate body. Version 11 stores the time map, the amplitude mode,
//! and its coefficient in both places. Version 13 adds
//! [`ColdRate::continuum_estimate`] to each row, version 15
//! [`ColdRate::linear`], and version 17 [`ColdRate::meeting`]. From version 19 on
//! each row ends with the list of [`parts`], and a further field needs no version
//! of its own. A bar that was saved without [`ColdRate::unstable_bar`] leaves that part
//! out, so a rate by [`ColdFluctuation::Shooting`] from such a file is refused.
//! Bit 1 of the Jacobi-flow flag is [`CertifyOptions::feast_hill`].
//! A byte of 0 or 1 resumes on the dense Hill default.
//! Versions 3 through 10, 12, 14, 16, 18 and 20 are the ladder codec in `cold`.
//!
//! The file is little-endian. Twelve header bytes are the magic `SICD`, the
//! version `u32`, and the ISO-HDLC CRC-32 of those version bytes followed by
//! the payload. The ladder codec in the parent module reads the same header,
//! checksum and option tags, and keeps its own version list. The payload is
//! the model digest, the system (masses, saddle,
//! energy, molecule flag, periodic flag), the cold options, the route, every
//! beta, and one finite rate per stored station. A station count below the
//! temperature count is a prefix. This unit does not solve the stations that
//! are missing, and it does not seal a refused station or a
//! Dirichlet-to-Neumann record.

pub(super) mod parts;

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    AmplitudeMode, CarriedFallback, CertifyOptions, ColdCurvature, ColdDeterminant,
    ColdFluctuation, ColdGridMap, ColdLadderRoute, ColdMap, ColdOptions, ColdRate, ColdSystem,
    ColdRotors, EstimatorOptions,
};
use crate::error::{CheckpointRefusal, NumericRefusal, SiError};
use crate::hill::LN_KAPPA_CERTIFICATION_BAR;
use crate::newton::{KrylovSolver, LinearResidual, NewtonIterate, StepMetric};
use parts::Parts;

const SICD_MAGIC: &[u8; 4] = b"SICD";
const SICD_VERSION: u32 = 19;
/// Files with the ratio of the orbit to another one, without the tagged parts.
const SICD_VERSION_MEETING: u32 = 17;
/// Files that say whether the orbit is straight, without its ratio to another one.
const SICD_VERSION_LINEAR: u32 = 15;
/// Files with the continuum estimate that don't say whether the orbit is straight.
const SICD_VERSION_CONTINUUM: u32 = 13;
/// Files with the time map and the amplitude, without the continuum estimate.
const SICD_VERSION_REPRESENTATION: u32 = 11;
/// Develop files. They carry Chirp, no amplitude byte, and a zero coefficient.
const SICD_VERSION_HISTORICAL: u32 = 2;
/// Bytes of one Newton record when every optional field is absent.
///
/// Eight `u64`/`f64` words and seven tags: the step metric, the linear
/// residual, the absent line search, the absent trust radius, the accepted
/// flag, the absent Krylov solver, and the absent Krylov residual.
const NEWTON_ITERATE_MIN_BYTES: usize = 71;
const DTN_RECORD_NOT_SEALED: &str =
    "a Dirichlet-to-Neumann record is not sealed by this checkpoint";

static CHECKPOINT_TMP: AtomicU64 = AtomicU64::new(0);

fn next_checkpoint_tmp() -> u64 {
    CHECKPOINT_TMP.fetch_add(1, Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn checkpoint_tmp_current() -> u64 {
    CHECKPOINT_TMP.load(Ordering::Relaxed)
}

/// Where [`write_cold_ladder_checkpoint`] puts a sealed ladder.
///
/// The named path appears only after the sealed bytes are in place.
pub struct ColdCheckpoint<'a> {
    pub path: &'a Path,
    /// Bytes that name the surface. A different digest is [`CheckpointRefusal::Model`].
    pub model_digest: &'a [u8],
    /// Options stored with the stations. A different value is [`CheckpointRefusal::System`].
    pub options: ColdOptions<'a>,
}

/// Replace `checkpoint.path` with a sealed record of `rates`.
///
/// `rates` may be shorter than `betas`. A longer list, a non-finite field, a
/// Dirichlet-to-Neumann record, or a path that cannot be written is refused
/// and the named file is left as it was.
pub fn write_cold_ladder_checkpoint(
    system: &ColdSystem<'_>,
    betas: &[f64],
    route: ColdLadderRoute,
    rates: &[ColdRate],
    checkpoint: &ColdCheckpoint<'_>,
) -> Result<(), SiError> {
    refuse_caller(system, betas)?;
    refuse_unstored(&checkpoint.options)?;
    if rates.len() > betas.len() {
        return Err(SiError::value(
            "cold checkpoint has more stations than temperatures",
        ));
    }
    for rate in rates {
        if rate.dtn.is_some() {
            return Err(SiError::runtime(DTN_RECORD_NOT_SEALED));
        }
        require_stored_rate(rate)?;
    }
    checkpoint_path_ready(checkpoint.path)?;
    let payload = encode_unchecked(
        checkpoint.model_digest,
        system,
        &checkpoint.options,
        route,
        betas,
        rates,
    )?;
    replace_file(checkpoint.path, &seal(&payload))
}

/// Read a sealed ladder and refuse a file that does not match the caller.
///
/// The result is the stored prefix. Stations that were not written are not
/// solved here. A truncated file, a wrong magic, a version besides 2, 11, 13, 15, 17
/// or 19, or a checksum off the version word and the payload is
/// [`SiError::Runtime`], and so is a rate by [`ColdFluctuation::Shooting`] that was saved
/// without [`ColdRate::unstable_bar`]. A different digest is [`CheckpointRefusal::Model`].
/// A different system or option value is [`CheckpointRefusal::System`].
/// A stored count that does not fit the unread bytes is
/// [`CheckpointRefusal::Corrupt`]. A non-finite stored rate is
/// [`NumericRefusal::NonFiniteStoredRate`].
pub fn read_cold_ladder_checkpoint(
    system: &ColdSystem<'_>,
    betas: &[f64],
    route: ColdLadderRoute,
    checkpoint: &ColdCheckpoint<'_>,
) -> Result<Vec<ColdRate>, SiError> {
    refuse_caller(system, betas)?;
    checkpoint_path_ready(checkpoint.path)?;
    let bytes = fs::read(checkpoint.path)
        .map_err(|err| SiError::runtime(format!("read {}: {err}", checkpoint.path.display())))?;
    let (rates, complete) = decode_checked(
        &bytes,
        checkpoint.model_digest,
        system,
        &checkpoint.options,
        route,
        betas,
    )?;
    if !complete && has_unstable_bar(&checkpoint.options) {
        return Err(SiError::runtime(
            "an older version wrote this cold checkpoint, and its rates leave the orbit's own \
             unstable mode out of their error; solve them again",
        ));
    }
    Ok(rates)
}

/// Whether a rate with these options can have a [`ColdRate::unstable_bar`]. Without that
/// part from the file its `bar` is too small. Only the determinant by shooting has one.
pub(super) fn has_unstable_bar(options: &ColdOptions<'_>) -> bool {
    options.fluctuation == ColdFluctuation::Shooting
}

/// The file has no field for the target or the rotors, so a resumed ladder could
/// not tell with which ones its stations were solved.
pub(crate) fn refuse_unstored(options: &ColdOptions<'_>) -> Result<(), SiError> {
    if options.ln_kappa_target.to_bits() == LN_KAPPA_CERTIFICATION_BAR.to_bits() {
        return match options.rotors {
            ColdRotors::Same => Ok(()),
            ColdRotors::Any => Err(SiError::value(
                "a cold checkpoint holds only orbits with the rotations of their saddle",
            )),
        };
    }
    Err(SiError::value(
        "a cold checkpoint holds only stations solved to the default target of ln kappa",
    ))
}

fn refuse_caller(system: &ColdSystem<'_>, betas: &[f64]) -> Result<(), SiError> {
    for value in system.masses {
        finite_input(*value, "mass")?;
    }
    for value in system.x_ts {
        finite_input(*value, "saddle")?;
    }
    finite_input(system.e_ts, "saddle energy")?;
    for value in betas {
        finite_input(*value, "beta")?;
    }
    Ok(())
}

fn finite_input(value: f64, quantity: &'static str) -> Result<(), SiError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(SiError::NonFinite {
            quantity: quantity.into(),
        })
    }
}

pub(super) fn require_finite_stored(value: f64) -> Result<(), SiError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(SiError::numeric(NumericRefusal::NonFiniteStoredRate))
    }
}

pub(super) fn require_stored_opt(value: Option<f64>) -> Result<(), SiError> {
    match value {
        Some(value) => require_finite_stored(value),
        None => Ok(()),
    }
}

fn require_stored_rate(rate: &ColdRate) -> Result<(), SiError> {
    require_finite_stored(rate.log_kappa)?;
    require_finite_stored(rate.bar)?;
    require_finite_stored(rate.det_bar)?;
    require_stored_opt(rate.continuum_estimate)?;
    require_stored_opt(rate.meeting)?;
    if let Some(Ok(size)) = rate.product_change {
        require_finite_stored(size)?;
    }
    require_stored_opt(rate.energy_bar)?;
    require_stored_opt(rate.unstable_bar)?;
    require_finite_stored(rate.from_saddle)?;
    for noise in [rate.force_noise, rate.measured_noise]
        .into_iter()
        .flatten()
    {
        require_finite_stored(noise.size)?;
        require_finite_stored(noise.allowed)?;
        require_finite_stored(noise.target)?;
    }
    (rate.curvature_jumps.iter().copied()).try_for_each(require_finite_stored)?;
    require_finite_stored(rate.orbit_bar)?;
    require_finite_stored(rate.roundoff_bar)?;
    require_finite_stored(rate.symmetry_bar)?;
    require_finite_stored(rate.action)?;
    require_finite_stored(rate.log_det)?;
    require_finite_stored(rate.phase)?;
    require_finite_stored(rate.log_rot)?;
    require_finite_stored(rate.log_2sinh)?;
    require_finite_stored(rate.b_int)?;
    require_finite_stored(rate.residual_norm)?;
    require_finite_stored(rate.contraction_diagnostic)?;
    match rate.index_margin {
        Some((gap, radius)) => {
            require_finite_stored(gap)?;
            require_finite_stored(radius)?;
        }
        None => {}
    }
    require_finite_stored(rate.spectrum_bar)?;
    require_finite_stored(rate.cosine_tail_fraction)?;
    require_finite_stored(rate.theta_star)?;
    require_finite_stored(rate.sigma)?;
    require_finite_stored(rate.amplitude)?;
    for value in &rate.coeff {
        require_finite_stored(*value)?;
    }
    require_finite_stored(rate.morse_hessian_cond)?;
    require_finite_stored(rate.morse_kink_schur)?;
    require_stored_opt(rate.sector_dirichlet_cond)?;
    require_stored_opt(rate.sector_neumann_cond)?;
    require_stored_opt(rate.sector_kink_schur_abs)?;
    for step in &rate.newton {
        require_finite_stored(step.residual_norm)?;
        require_finite_stored(step.step_norm)?;
        require_finite_stored(step.relative_residual)?;
        require_finite_stored(step.tolerance)?;
        require_finite_stored(step.state_step_norm)?;
        require_finite_stored(step.weighted_step_norm)?;
        require_stored_opt(step.line_search)?;
        require_stored_opt(step.trust_radius)?;
        require_stored_opt(step.krylov_final_relative_residual)?;
    }
    Ok(())
}

pub(super) fn checkpoint_path_ready(path: &Path) -> Result<(), SiError> {
    if path.as_os_str().is_empty() {
        return Err(SiError::value("the checkpoint path is empty"));
    }
    if path.is_dir() {
        return Err(SiError::value("the checkpoint path is a directory"));
    }
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    if !parent.is_dir() {
        return Err(SiError::value(format!(
            "the checkpoint directory {} does not exist",
            parent.display()
        )));
    }
    Ok(())
}

struct Put {
    bytes: Vec<u8>,
}

impl Put {
    fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }
    fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }
    fn f64(&mut self, value: f64) {
        self.u64(value.to_bits());
    }
    fn flag(&mut self, value: bool) {
        self.u8(u8::from(value));
    }
    fn opt_f64(&mut self, value: Option<f64>) {
        match value {
            None => self.u8(0),
            Some(value) => {
                self.u8(1);
                self.f64(value);
            }
        }
    }
    fn opt_flag(&mut self, value: Option<bool>) {
        match value {
            None => self.u8(0),
            Some(value) => {
                self.u8(1);
                self.flag(value);
            }
        }
    }
    fn bytes(&mut self, value: &[u8]) -> Result<(), SiError> {
        let n = u64::try_from(value.len())
            .map_err(|_| SiError::runtime("a checkpoint byte string does not fit"))?;
        self.u64(n);
        self.bytes.extend_from_slice(value);
        Ok(())
    }
}

struct Get<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Get<'a> {
    fn remaining(&self) -> Result<usize, SiError> {
        self.bytes
            .len()
            .checked_sub(self.at)
            .ok_or_else(|| SiError::runtime("cold checkpoint cursor passed the end"))
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], SiError> {
        let end = self
            .at
            .checked_add(n)
            .ok_or_else(|| SiError::runtime("cold checkpoint cursor overflowed"))?;
        if end > self.bytes.len() {
            return Err(SiError::runtime("cold checkpoint ended early"));
        }
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8, SiError> {
        Ok(self.take(1)?[0])
    }
    fn u64(&mut self) -> Result<u64, SiError> {
        let bytes = self.take(8)?;
        let mut word = [0u8; 8];
        word.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(word))
    }
    fn f64(&mut self) -> Result<f64, SiError> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn flag(&mut self) -> Result<bool, SiError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(SiError::runtime("cold checkpoint flag was not 0 or 1")),
        }
    }
    fn opt_f64(&mut self) -> Result<Option<f64>, SiError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.f64()?)),
            _ => Err(SiError::runtime("cold checkpoint optional was not 0 or 1")),
        }
    }
    fn opt_flag(&mut self) -> Result<Option<bool>, SiError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.flag()?)),
            _ => Err(SiError::runtime("cold checkpoint optional was not 0 or 1")),
        }
    }
    /// A count from the file. `checked_mul` against the unread bytes runs
    /// before any buffer for those elements exists.
    fn declared_count(&mut self, stride: usize) -> Result<usize, SiError> {
        let corrupt = SiError::checkpoint(CheckpointRefusal::Corrupt);
        let count = usize::try_from(self.u64()?).map_err(|_| corrupt.clone())?;
        let bytes = count
            .checked_mul(stride)
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or(corrupt.clone())?;
        if bytes > self.remaining()? {
            return Err(corrupt);
        }
        Ok(count)
    }
    fn vec(&mut self) -> Result<Vec<f64>, SiError> {
        let n = self.declared_count(std::mem::size_of::<f64>())?;
        let mut out = Vec::new();
        for _ in 0..n {
            out.push(self.f64()?);
        }
        Ok(out)
    }
    fn raw(&mut self) -> Result<Vec<u8>, SiError> {
        let n = self.declared_count(1)?;
        Ok(self.take(n)?.to_vec())
    }
    fn text(&mut self) -> Result<String, SiError> {
        let bytes = self.raw()?;
        String::from_utf8(bytes).map_err(|_| SiError::runtime("cold checkpoint text was not utf-8"))
    }
}

fn put_usize(out: &mut Put, value: usize) -> Result<(), SiError> {
    let value =
        u64::try_from(value).map_err(|_| SiError::runtime("a checkpoint count does not fit"))?;
    out.u64(value);
    Ok(())
}

fn get_usize(inp: &mut Get<'_>) -> Result<usize, SiError> {
    usize::try_from(inp.u64()?).map_err(|_| SiError::runtime("a checkpoint count does not fit"))
}

/// ISO-HDLC CRC-32, the checksum of PNG and of the SICD header.
pub(super) fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

pub(super) fn version_crc(version: u32, payload: &[u8]) -> u32 {
    let mut covered = Vec::with_capacity(4 + payload.len());
    covered.extend_from_slice(&version.to_le_bytes());
    covered.extend_from_slice(payload);
    crc32(&covered)
}

fn seal(payload: &[u8]) -> Vec<u8> {
    seal_version(SICD_VERSION, payload)
}

pub(super) fn seal_version(version: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + payload.len());
    out.extend_from_slice(SICD_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&version_crc(version, payload).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// Magic, version word and checksum. The caller names the versions it reads.
fn framed(bytes: &[u8]) -> Result<(u32, &[u8]), SiError> {
    if bytes.len() < 12 {
        return Err(SiError::runtime("cold checkpoint file is truncated"));
    }
    if &bytes[..4] != SICD_MAGIC {
        return Err(SiError::runtime("cold checkpoint magic is not SICD"));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let stored = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let payload = &bytes[12..];
    if version_crc(version, payload) != stored {
        return Err(SiError::runtime("cold checkpoint checksum does not match"));
    }
    Ok((version, payload))
}

fn refuse_version(version: u32, accepted: &str) -> SiError {
    SiError::runtime(format!(
        "cold checkpoint version {version} is not {accepted}"
    ))
}

fn open_sealed(bytes: &[u8]) -> Result<(u32, &[u8]), SiError> {
    let (version, payload) = framed(bytes)?;
    if !matches!(
        version,
        SICD_VERSION_HISTORICAL
            | SICD_VERSION_REPRESENTATION
            | SICD_VERSION_CONTINUUM
            | SICD_VERSION_LINEAR
            | SICD_VERSION_MEETING
            | SICD_VERSION
    ) {
        return Err(refuse_version(version, "2, 11, 13, 15, 17, or 19"));
    }
    Ok((version, payload))
}

/// Ladder files use versions 3 through 10, 12, 14, 16, 18 and 20. Versions 2, 11, 13,
/// 15, 17 and 19 are this module's prefix layout, so a ladder reader refuses them.
pub(super) fn open_ladder(bytes: &[u8]) -> Result<(u32, &[u8]), SiError> {
    let (version, payload) = framed(bytes)?;
    if !matches!(
        version,
        3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 14 | 16 | 18 | 20
    ) {
        return Err(refuse_version(
            version,
            "3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, or 20",
        ));
    }
    Ok((version, payload))
}

/// Puts `bytes` at `path` in one step: a temporary in the same directory is
/// written, synchronized and renamed, and the directory is synchronized.
///
/// Its name holds the process and a number that no other write of the process
/// draws. A name that is already taken, such as the leftover of an ended
/// process, stays as it is and the next number is tried.
pub(super) fn replace_file(path: &Path, bytes: &[u8]) -> Result<(), SiError> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    if !parent.is_dir() {
        return Err(SiError::value(format!(
            "the checkpoint directory {} does not exist",
            parent.display()
        )));
    }
    loop {
        let n = next_checkpoint_tmp();
        let mut name = path.as_os_str().to_os_string();
        name.push(format!(".{}.{n}.tmp", std::process::id()));
        let tmp = PathBuf::from(&name);
        let mut file = match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(SiError::runtime(format!("write {}: {err}", tmp.display())));
            }
        };
        let wrote = file.write_all(bytes).and_then(|_| file.sync_all());
        if let Err(err) = wrote {
            let _ = fs::remove_file(&tmp);
            return Err(SiError::runtime(format!("write {}: {err}", tmp.display())));
        }
        if let Err(err) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(SiError::runtime(format!(
                "rename {} to {}: {err}",
                tmp.display(),
                path.display()
            )));
        }
        let dir = File::open(parent)
            .map_err(|err| SiError::runtime(format!("sync {}: {err}", parent.display())))?;
        dir.sync_all()
            .map_err(|err| SiError::runtime(format!("sync {}: {err}", parent.display())))?;
        return Ok(());
    }
}

pub(super) fn route_tag(route: ColdLadderRoute) -> u8 {
    match route {
        ColdLadderRoute::Independent => 0,
        ColdLadderRoute::BetaRecycled => 1,
        ColdLadderRoute::BetaTangent => 2,
    }
}

pub(super) fn route_from_tag(tag: u8) -> Result<ColdLadderRoute, SiError> {
    match tag {
        0 => Ok(ColdLadderRoute::Independent),
        1 => Ok(ColdLadderRoute::BetaRecycled),
        2 => Ok(ColdLadderRoute::BetaTangent),
        _ => Err(SiError::runtime("cold checkpoint route tag is unknown")),
    }
}

pub(super) fn grid_tag(map: ColdGridMap) -> u8 {
    match map {
        ColdGridMap::KineticMoments => 0,
        ColdGridMap::CosineDecay => 1,
        ColdGridMap::NearestPole => 2,
    }
}

pub(super) fn grid_from_tag(tag: u8) -> Result<ColdGridMap, SiError> {
    match tag {
        0 => Ok(ColdGridMap::KineticMoments),
        1 => Ok(ColdGridMap::CosineDecay),
        2 => Ok(ColdGridMap::NearestPole),
        _ => Err(SiError::runtime("cold checkpoint grid map is unknown")),
    }
}

pub(super) fn determinant_tag(determinant: ColdDeterminant) -> u8 {
    match determinant {
        ColdDeterminant::UniformStormer => 0,
        ColdDeterminant::ChirpLogDomain => 1,
    }
}

pub(super) fn determinant_from_tag(tag: u8) -> Result<ColdDeterminant, SiError> {
    match tag {
        0 => Ok(ColdDeterminant::UniformStormer),
        1 => Ok(ColdDeterminant::ChirpLogDomain),
        _ => Err(SiError::runtime("cold checkpoint determinant is unknown")),
    }
}

pub(super) fn fluctuation_tag(fluctuation: ColdFluctuation) -> u8 {
    match fluctuation {
        ColdFluctuation::Shooting => 0,
        ColdFluctuation::DtnPanels => 1,
    }
}

fn fluctuation_from_tag(tag: u8) -> Result<ColdFluctuation, SiError> {
    match tag {
        0 => Ok(ColdFluctuation::Shooting),
        1 => Ok(ColdFluctuation::DtnPanels),
        _ => Err(SiError::runtime(
            "cold checkpoint fluctuation tag is unknown",
        )),
    }
}

pub(super) fn curvature_tag(curvature: ColdCurvature) -> Result<u8, SiError> {
    match curvature {
        ColdCurvature::Surface => Ok(0),
        ColdCurvature::Carried => Ok(1),
        ColdCurvature::Interpolated => Ok(2),
        ColdCurvature::Products => Ok(3),
        ColdCurvature::Secant(_) => Err(SiError::value(
            "the secant curvature schedule is cold_ln_kappa_with_curvature",
        )),
    }
}

fn curvature_from_tag(tag: u8) -> Result<ColdCurvature, SiError> {
    match tag {
        0 => Ok(ColdCurvature::Surface),
        1 => Ok(ColdCurvature::Carried),
        2 => Ok(ColdCurvature::Interpolated),
        3 => Ok(ColdCurvature::Products),
        _ => Err(SiError::runtime("cold checkpoint curvature tag is unknown")),
    }
}

fn write_representation(out: &mut Put, map: ColdMap, mode: AmplitudeMode, coefficient: f64) {
    out.u8(match map {
        ColdMap::Plain => 0,
        ColdMap::Chirp => 1,
    });
    out.u8(match mode {
        AmplitudeMode::None => 0,
        AmplitudeMode::Envelope => 1,
        AmplitudeMode::WeightedGram => 2,
    });
    out.f64(coefficient);
}

fn read_representation(inp: &mut Get<'_>) -> Result<(ColdMap, AmplitudeMode, f64), SiError> {
    let map = match inp.u8()? {
        0 => ColdMap::Plain,
        1 => ColdMap::Chirp,
        _ => return Err(SiError::runtime("cold checkpoint time map is unknown")),
    };
    let mode = match inp.u8()? {
        0 => AmplitudeMode::None,
        1 => AmplitudeMode::Envelope,
        2 => AmplitudeMode::WeightedGram,
        _ => {
            return Err(SiError::runtime(
                "cold checkpoint amplitude mode is unknown",
            ))
        }
    };
    Ok((map, mode, inp.f64()?))
}

fn historical_representation() -> (ColdMap, AmplitudeMode, f64) {
    (ColdMap::Chirp, AmplitudeMode::None, 0.0)
}

fn write_identity(
    out: &mut Put,
    digest: &[u8],
    system: &ColdSystem<'_>,
    options: &ColdOptions<'_>,
    route: ColdLadderRoute,
    betas: &[f64],
    representation: bool,
) -> Result<(), SiError> {
    out.bytes(digest)?;
    put_usize(out, system.masses.len())?;
    for value in system.masses {
        out.f64(*value);
    }
    put_usize(out, system.x_ts.len())?;
    for value in system.x_ts {
        out.f64(*value);
    }
    out.f64(system.e_ts);
    out.flag(system.molecule);
    out.flag(system.periodic);
    put_usize(out, options.minimum_cosines)?;
    out.u8(grid_tag(options.grid_map));
    out.flag(options.slope_rung);
    out.u8(determinant_tag(options.determinant));
    out.flag(options.certify.strict);
    // Bit 0 is the Jacobi-flow gate. Bit 1 is `feast_hill`. Older files
    // stored a 0 or 1 flag, which keeps the dense Hill default.
    let mut certify_gate = u8::from(options.certify.jacobi_flow);
    if options.certify.feast_hill {
        certify_gate |= 2;
    }
    out.u8(certify_gate);
    out.u8(fluctuation_tag(options.fluctuation));
    out.flag(options.estimate.fairgrieve_jepson);
    out.flag(options.principal_axes);
    out.u8(curvature_tag(options.curvature)?);
    if representation {
        write_representation(
            out,
            options.map,
            options.amplitude,
            options.amplitude_coefficient,
        );
    }
    out.u8(route_tag(route));
    put_usize(out, betas.len())?;
    for beta in betas {
        out.f64(*beta);
    }
    Ok(())
}

fn same_bits(stored: &[f64], live: &[f64]) -> bool {
    stored.len() == live.len()
        && stored
            .iter()
            .zip(live)
            .all(|(stored, live)| stored.to_bits() == live.to_bits())
}

fn finite_stored_vec(values: &[f64], quantity: &'static str) -> Result<(), SiError> {
    for value in values {
        finite_input(*value, quantity)?;
    }
    Ok(())
}

fn step_metric_tag(metric: StepMetric) -> u8 {
    match metric {
        StepMetric::ColdPath => 0,
        StepMetric::CoefficientInfinity => 1,
    }
}

fn step_metric_from_tag(tag: u8) -> Result<StepMetric, SiError> {
    match tag {
        0 => Ok(StepMetric::ColdPath),
        1 => Ok(StepMetric::CoefficientInfinity),
        _ => Err(SiError::runtime("a Newton step metric tag is unknown")),
    }
}

fn linear_tag(residual: LinearResidual) -> u8 {
    match residual {
        LinearResidual::True => 0,
        LinearResidual::GmresEstimate => 1,
        LinearResidual::MinresEstimate => 2,
        LinearResidual::Factored => 3,
    }
}

fn linear_from_tag(tag: u8) -> Result<LinearResidual, SiError> {
    match tag {
        0 => Ok(LinearResidual::True),
        1 => Ok(LinearResidual::GmresEstimate),
        2 => Ok(LinearResidual::MinresEstimate),
        3 => Ok(LinearResidual::Factored),
        _ => Err(SiError::runtime("a Newton linear-residual tag is unknown")),
    }
}

fn krylov_tag(solver: KrylovSolver) -> u8 {
    match solver {
        KrylovSolver::Gmres => 0,
        KrylovSolver::Minres => 1,
        KrylovSolver::Fgmres => 2,
    }
}

fn krylov_from_tag(tag: u8) -> Result<KrylovSolver, SiError> {
    match tag {
        0 => Ok(KrylovSolver::Gmres),
        1 => Ok(KrylovSolver::Minres),
        2 => Ok(KrylovSolver::Fgmres),
        _ => Err(SiError::runtime("a Newton Krylov solver tag is unknown")),
    }
}

fn write_iterate(out: &mut Put, step: &NewtonIterate) {
    out.u64(step.iteration as u64);
    out.f64(step.residual_norm);
    out.f64(step.step_norm);
    out.u8(step_metric_tag(step.step_metric));
    out.u64(step.krylov_iterations as u64);
    out.f64(step.relative_residual);
    out.u8(linear_tag(step.linear_residual));
    out.opt_f64(step.line_search);
    out.opt_f64(step.trust_radius);
    out.flag(step.accepted);
    out.f64(step.tolerance);
    out.f64(step.state_step_norm);
    out.f64(step.weighted_step_norm);
    match step.krylov_solver {
        None => out.u8(0),
        Some(solver) => {
            out.u8(1);
            out.u8(krylov_tag(solver));
        }
    }
    out.opt_f64(step.krylov_final_relative_residual);
}

fn read_iterate(inp: &mut Get<'_>) -> Result<NewtonIterate, SiError> {
    let iteration = usize::try_from(inp.u64()?)
        .map_err(|_| SiError::runtime("a Newton iteration index does not fit"))?;
    let residual_norm = inp.f64()?;
    let step_norm = inp.f64()?;
    let step_metric = step_metric_from_tag(inp.u8()?)?;
    let krylov_iterations = usize::try_from(inp.u64()?)
        .map_err(|_| SiError::runtime("a Newton Krylov count does not fit"))?;
    let relative_residual = inp.f64()?;
    let linear_residual = linear_from_tag(inp.u8()?)?;
    let line_search = inp.opt_f64()?;
    let trust_radius = inp.opt_f64()?;
    let accepted = inp.flag()?;
    let tolerance = inp.f64()?;
    let state_step_norm = inp.f64()?;
    let weighted_step_norm = inp.f64()?;
    let krylov_solver = match inp.u8()? {
        0 => None,
        1 => Some(krylov_from_tag(inp.u8()?)?),
        _ => return Err(SiError::runtime("a Newton Krylov solver tag is unknown")),
    };
    let krylov_final_relative_residual = inp.opt_f64()?;
    Ok(NewtonIterate {
        iteration,
        residual_norm,
        step_norm,
        step_metric,
        krylov_iterations,
        relative_residual,
        linear_residual,
        line_search,
        trust_radius,
        accepted,
        tolerance,
        state_step_norm,
        weighted_step_norm,
        krylov_solver,
        krylov_final_relative_residual,
    })
}

fn write_rate_body(out: &mut Put, rate: &ColdRate, representation: bool) -> Result<(), SiError> {
    out.f64(rate.log_kappa);
    out.f64(rate.bar);
    out.f64(rate.det_bar);
    out.f64(rate.orbit_bar);
    out.f64(rate.roundoff_bar);
    out.f64(rate.symmetry_bar);
    out.u64(rate.forces);
    out.u64(rate.hvps);
    out.f64(rate.action);
    out.f64(rate.log_det);
    out.f64(rate.phase);
    out.f64(rate.log_rot);
    out.f64(rate.log_2sinh);
    out.f64(rate.b_int);
    out.f64(rate.residual_norm);
    out.f64(rate.contraction_diagnostic);
    put_usize(out, rate.index_one_count)?;
    out.u64(rate.index_products);
    match rate.flow_index {
        None => out.u8(0),
        Some(flow) => {
            out.u8(1);
            put_usize(out, flow)?;
        }
    }
    match rate.flow_hvps {
        None => out.u8(0),
        Some(products) => {
            out.u8(1);
            out.u64(products);
        }
    }
    put_usize(out, rate.k_count)?;
    put_usize(out, rate.rungs)?;
    put_usize(out, rate.rejected)?;
    put_usize(out, rate.doublings)?;
    out.flag(rate.tangent_rejected);
    put_usize(out, rate.newton_steps)?;
    out.u64(rate.saddle_hvps);
    out.u64(rate.orbit_hvps);
    out.u64(rate.det_hvps);
    put_usize(out, rate.det_levels)?;
    put_usize(out, rate.det_panels)?;
    out.u64(rate.index_hvps);
    match rate.index_margin {
        None => out.u8(0),
        Some((gap, radius)) => {
            out.u8(1);
            out.f64(gap);
            out.f64(radius);
        }
    }
    out.f64(rate.spectrum_bar);
    match &rate.carried_fallback {
        None => out.u8(0),
        Some(fallback) => {
            out.u8(1);
            out.bytes(fallback.reason.as_bytes())?;
            out.u64(fallback.forces);
            out.u64(fallback.hvps);
        }
    }
    out.f64(rate.cosine_tail_fraction);
    out.f64(rate.theta_star);
    out.f64(rate.sigma);
    put_usize(out, rate.coeff.len())?;
    for value in &rate.coeff {
        out.f64(*value);
    }
    if rate.dtn.is_some() {
        return Err(SiError::runtime(DTN_RECORD_NOT_SEALED));
    }
    out.u8(0);
    out.f64(rate.morse_hessian_cond);
    out.f64(rate.morse_kink_schur);
    out.opt_f64(rate.sector_dirichlet_cond);
    out.opt_f64(rate.sector_neumann_cond);
    out.opt_f64(rate.sector_kink_schur_abs);
    if representation {
        write_representation(out, rate.map, rate.amplitude_mode, rate.amplitude);
    }
    put_usize(out, rate.newton.len())?;
    for step in &rate.newton {
        write_iterate(out, step);
    }
    Ok(())
}

fn read_margin(inp: &mut Get<'_>) -> Result<Option<(f64, f64)>, SiError> {
    match inp.u8()? {
        0 => Ok(None),
        1 => Ok(Some((inp.f64()?, inp.f64()?))),
        _ => Err(SiError::runtime(
            "cold checkpoint index margin tag is unknown",
        )),
    }
}

fn read_fallback(inp: &mut Get<'_>) -> Result<Option<CarriedFallback>, SiError> {
    match inp.u8()? {
        0 => Ok(None),
        1 => Ok(Some(CarriedFallback {
            reason: inp.text()?,
            forces: inp.u64()?,
            hvps: inp.u64()?,
        })),
        _ => Err(SiError::runtime(
            "cold checkpoint carried-fallback tag is unknown",
        )),
    }
}

fn read_newton(inp: &mut Get<'_>) -> Result<Vec<NewtonIterate>, SiError> {
    let n_trace = inp.declared_count(NEWTON_ITERATE_MIN_BYTES)?;
    // The in-memory record is larger than the serialized minimum. Refuse a
    // reservation that would panic before any buffer exists.
    if n_trace
        .checked_mul(std::mem::size_of::<NewtonIterate>())
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(SiError::checkpoint(CheckpointRefusal::Corrupt));
    }
    let mut newton = Vec::new();
    for _ in 0..n_trace {
        newton.push(read_iterate(inp)?);
    }
    Ok(newton)
}

fn read_rate(inp: &mut Get<'_>, version: u32) -> Result<ColdRate, SiError> {
    let log_kappa = inp.f64()?;
    let bar = inp.f64()?;
    let det_bar = inp.f64()?;
    let orbit_bar = inp.f64()?;
    let roundoff_bar = inp.f64()?;
    let symmetry_bar = inp.f64()?;
    let forces = inp.u64()?;
    let hvps = inp.u64()?;
    let action = inp.f64()?;
    let log_det = inp.f64()?;
    let phase = inp.f64()?;
    let log_rot = inp.f64()?;
    let log_2sinh = inp.f64()?;
    let b_int = inp.f64()?;
    let residual_norm = inp.f64()?;
    let contraction_diagnostic = inp.f64()?;
    let index_one_count = get_usize(inp)?;
    let index_products = inp.u64()?;
    let flow_index = match inp.u8()? {
        0 => None,
        1 => Some(get_usize(inp)?),
        _ => {
            return Err(SiError::runtime(
                "cold checkpoint flow index tag is unknown",
            ))
        }
    };
    let flow_hvps = match inp.u8()? {
        0 => None,
        1 => Some(inp.u64()?),
        _ => {
            return Err(SiError::runtime(
                "cold checkpoint flow product tag is unknown",
            ))
        }
    };
    let k_count = get_usize(inp)?;
    let rungs = get_usize(inp)?;
    let rejected = get_usize(inp)?;
    let doublings = get_usize(inp)?;
    let tangent_rejected = inp.flag()?;
    let newton_steps = get_usize(inp)?;
    let saddle_hvps = inp.u64()?;
    let orbit_hvps = inp.u64()?;
    let det_hvps = inp.u64()?;
    let det_levels = get_usize(inp)?;
    let det_panels = get_usize(inp)?;
    let index_hvps = inp.u64()?;
    let index_margin = read_margin(inp)?;
    let spectrum_bar = inp.f64()?;
    let carried_fallback = read_fallback(inp)?;
    let cosine_tail_fraction = inp.f64()?;
    let theta_star = inp.f64()?;
    let sigma = inp.f64()?;
    let coeff = inp.vec()?;
    match inp.u8()? {
        0 => {}
        1 => return Err(SiError::runtime(DTN_RECORD_NOT_SEALED)),
        _ => {
            return Err(SiError::runtime(
                "cold checkpoint determinant record tag is unknown",
            ))
        }
    }
    let morse_hessian_cond = inp.f64()?;
    let morse_kink_schur = inp.f64()?;
    let sector_dirichlet_cond = inp.opt_f64()?;
    let sector_neumann_cond = inp.opt_f64()?;
    let sector_kink_schur_abs = inp.opt_f64()?;
    let (map, amplitude_mode, amplitude) = if version >= SICD_VERSION_REPRESENTATION {
        read_representation(inp)?
    } else {
        historical_representation()
    };
    let newton = read_newton(inp)?;
    let rate = ColdRate {
        log_kappa,
        bar,
        det_bar,
        continuum_estimate: None,
        product_change: None,
        unstable_bar: None,
        energy_bar: None,
        from_saddle: 0.0,
        force_noise: None,
        measured_noise: None,
        orbit_bar,
        roundoff_bar,
        symmetry_bar,
        forces,
        corner_forces: 0,
        at_corner: false,
        hvps,
        action,
        log_det,
        phase,
        log_rot,
        linear: None,
        log_2sinh,
        b_int,
        meeting: None,
        curvature_jumps: Vec::new(),
        residual_norm,
        contraction_diagnostic,
        index_one_count,
        index_products,
        flow_index,
        flow_hvps,
        k_count,
        rungs,
        rejected,
        doublings,
        tangent_rejected,
        newton_steps,
        saddle_hvps,
        orbit_hvps,
        det_hvps,
        det_levels,
        det_panels,
        index_hvps,
        index_margin,
        spectrum_bar,
        carried_fallback,
        cosine_tail_fraction,
        theta_star,
        sigma,
        coeff,
        dtn: None,
        newton,
        morse_hessian_cond,
        morse_kink_schur,
        sector_dirichlet_cond,
        sector_neumann_cond,
        sector_kink_schur_abs,
        map,
        amplitude_mode,
        amplitude,
        at_nodes: Default::default(),
    };
    require_stored_rate(&rate)?;
    Ok(rate)
}

fn encode_unchecked(
    digest: &[u8],
    system: &ColdSystem<'_>,
    options: &ColdOptions<'_>,
    route: ColdLadderRoute,
    betas: &[f64],
    rates: &[ColdRate],
) -> Result<Vec<u8>, SiError> {
    let mut out = Put { bytes: Vec::new() };
    write_identity(&mut out, digest, system, options, route, betas, true)?;
    put_usize(&mut out, rates.len())?;
    for rate in rates {
        out.u8(0);
        write_rate_body(&mut out, rate, true)?;
        out.opt_f64(rate.continuum_estimate);
        out.opt_flag(rate.linear);
        out.opt_f64(rate.meeting);
        out.bytes(&parts::write(rate))?;
    }
    Ok(out.bytes)
}

#[cfg(test)]
fn decode(
    bytes: &[u8],
    digest: &[u8],
    system: &ColdSystem<'_>,
    options: &ColdOptions<'_>,
    route: ColdLadderRoute,
    betas: &[f64],
) -> Result<Vec<ColdRate>, SiError> {
    decode_checked(bytes, digest, system, options, route, betas).map(|(rates, _)| rates)
}

/// The stored rates, and whether each was saved with [`ColdRate::unstable_bar`].
fn decode_checked(
    bytes: &[u8],
    digest: &[u8],
    system: &ColdSystem<'_>,
    options: &ColdOptions<'_>,
    route: ColdLadderRoute,
    betas: &[f64],
) -> Result<(Vec<ColdRate>, bool), SiError> {
    let (version, payload) = open_sealed(bytes)?;
    let mut inp = Get {
        bytes: payload,
        at: 0,
    };
    let stored_digest = inp.raw()?;
    if stored_digest.as_slice() != digest {
        return Err(SiError::checkpoint(CheckpointRefusal::Model));
    }
    let stored_masses = inp.vec()?;
    finite_stored_vec(&stored_masses, "mass")?;
    let stored_x = inp.vec()?;
    finite_stored_vec(&stored_x, "saddle")?;
    let stored_e = inp.f64()?;
    finite_input(stored_e, "saddle energy")?;
    let stored_molecule = inp.flag()?;
    let stored_periodic = inp.flag()?;
    let minimum_cosines = get_usize(&mut inp)?;
    let grid_map = grid_from_tag(inp.u8()?)?;
    let slope_rung = inp.flag()?;
    let determinant = determinant_from_tag(inp.u8()?)?;
    let strict = inp.flag()?;
    // Bit 0 is the Jacobi-flow gate. Bit 1 is `feast_hill`. A 0 or 1 byte
    // keeps the dense Hill default.
    let certify_gate = inp.u8()?;
    if certify_gate & !0b11 != 0 {
        return Err(SiError::runtime(
            "cold checkpoint certify gate was not 0, 1, 2, or 3",
        ));
    }
    let jacobi_flow = certify_gate & 1 != 0;
    let feast_hill = certify_gate & 2 != 0;
    let fluctuation = fluctuation_from_tag(inp.u8()?)?;
    let fairgrieve_jepson = inp.flag()?;
    let principal_axes = inp.flag()?;
    let curvature = curvature_from_tag(inp.u8()?)?;
    let (map, amplitude, amplitude_coefficient) = if version >= SICD_VERSION_REPRESENTATION {
        read_representation(&mut inp)?
    } else {
        historical_representation()
    };
    let stored_options = ColdOptions {
        minimum_cosines,
        grid_map,
        slope_rung,
        determinant,
        certify: CertifyOptions {
            strict,
            jacobi_flow,
            feast_hill,
        },
        fluctuation,
        estimate: EstimatorOptions { fairgrieve_jepson },
        principal_axes,
        curvature,
        trace: None,
        map,
        amplitude,
        amplitude_coefficient,
        ln_kappa_target: LN_KAPPA_CERTIFICATION_BAR,
        rotors: ColdRotors::Same,
        noisy_forces: false,
    };
    if !same_bits(&stored_masses, system.masses)
        || !same_bits(&stored_x, system.x_ts)
        || stored_e.to_bits() != system.e_ts.to_bits()
        || stored_molecule != system.molecule
        || stored_periodic != system.periodic
        || !stored_options.same_controls(options)
    {
        return Err(SiError::checkpoint(CheckpointRefusal::System));
    }
    let stored_route = route_from_tag(inp.u8()?)?;
    if stored_route != route {
        return Err(SiError::value("cold checkpoint route does not match"));
    }
    let n_beta = get_usize(&mut inp)?;
    if n_beta != betas.len() {
        return Err(SiError::value("cold checkpoint temperatures do not match"));
    }
    for beta in betas {
        let stored = inp.f64()?;
        finite_input(stored, "beta")?;
        if stored.to_bits() != beta.to_bits() {
            return Err(SiError::value("cold checkpoint temperatures do not match"));
        }
    }
    let n_row = inp.declared_count(1)?;
    if n_row > betas.len() {
        return Err(SiError::runtime(
            "cold checkpoint has more stations than temperatures",
        ));
    }
    let mut rows = Vec::new();
    let mut complete = true;
    for _ in 0..n_row {
        match inp.u8()? {
            0 => {
                let mut rate = read_rate(&mut inp, version)?;
                if version >= SICD_VERSION_CONTINUUM {
                    rate.continuum_estimate = inp.opt_f64()?;
                    require_stored_opt(rate.continuum_estimate)?;
                }
                if version >= SICD_VERSION_LINEAR {
                    rate.linear = inp.opt_flag()?;
                }
                if version >= SICD_VERSION_MEETING {
                    rate.meeting = inp.opt_f64()?;
                    require_stored_opt(rate.meeting)?;
                }
                let stored = if version >= SICD_VERSION {
                    inp.raw()?
                } else {
                    Vec::new()
                };
                let parts = Parts::read(&stored)?;
                complete &= parts.has_unstable_bar();
                parts.give_to(&mut rate)?;
                rows.push(rate);
            }
            _ => return Err(SiError::runtime("cold checkpoint row tag is unknown")),
        }
    }
    if inp.at != payload.len() {
        return Err(SiError::runtime("cold checkpoint has trailing bytes"));
    }
    Ok((rows, complete))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cold::ForceNoise;
    use crate::sector_dtn::{DtnDet, DtnGauge, DtnInertia};

    fn bits(left: f64, right: f64) -> bool {
        left.to_bits() == right.to_bits()
    }

    fn bits_opt(left: Option<f64>, right: Option<f64>) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(left), Some(right)) => bits(left, right),
            _ => false,
        }
    }

    fn same_iterate(left: &NewtonIterate, right: &NewtonIterate) -> bool {
        left.iteration == right.iteration
            && bits(left.residual_norm, right.residual_norm)
            && bits(left.step_norm, right.step_norm)
            && left.step_metric == right.step_metric
            && left.krylov_iterations == right.krylov_iterations
            && bits(left.relative_residual, right.relative_residual)
            && left.linear_residual == right.linear_residual
            && bits_opt(left.line_search, right.line_search)
            && bits_opt(left.trust_radius, right.trust_radius)
            && left.accepted == right.accepted
            && bits(left.tolerance, right.tolerance)
            && bits(left.state_step_norm, right.state_step_norm)
            && bits(left.weighted_step_norm, right.weighted_step_norm)
            && left.krylov_solver == right.krylov_solver
            && bits_opt(
                left.krylov_final_relative_residual,
                right.krylov_final_relative_residual,
            )
    }

    fn same_rate(left: &ColdRate, right: &ColdRate) -> bool {
        bits(left.log_kappa, right.log_kappa)
            && bits(left.bar, right.bar)
            && bits(left.det_bar, right.det_bar)
            && left.continuum_estimate.map(f64::to_bits)
                == right.continuum_estimate.map(f64::to_bits)
            && left.linear == right.linear
            && bits_opt(left.meeting, right.meeting)
            && left.product_change == right.product_change
            && bits_opt(left.energy_bar, right.energy_bar)
            && bits_opt(left.unstable_bar, right.unstable_bar)
            && left.force_noise == right.force_noise
            && left.measured_noise == right.measured_noise
            && left.curvature_jumps == right.curvature_jumps
            && left.corner_forces == right.corner_forces
            && left.at_corner == right.at_corner
            && bits(left.orbit_bar, right.orbit_bar)
            && bits(left.roundoff_bar, right.roundoff_bar)
            && bits(left.symmetry_bar, right.symmetry_bar)
            && left.forces == right.forces
            && left.hvps == right.hvps
            && bits(left.action, right.action)
            && bits(left.log_det, right.log_det)
            && bits(left.phase, right.phase)
            && bits(left.log_rot, right.log_rot)
            && bits(left.log_2sinh, right.log_2sinh)
            && bits(left.b_int, right.b_int)
            && bits(left.residual_norm, right.residual_norm)
            && bits(left.contraction_diagnostic, right.contraction_diagnostic)
            && left.index_one_count == right.index_one_count
            && left.index_products == right.index_products
            && left.flow_index == right.flow_index
            && left.flow_hvps == right.flow_hvps
            && left.k_count == right.k_count
            && left.rungs == right.rungs
            && left.rejected == right.rejected
            && left.doublings == right.doublings
            && left.tangent_rejected == right.tangent_rejected
            && left.newton_steps == right.newton_steps
            && left.saddle_hvps == right.saddle_hvps
            && left.orbit_hvps == right.orbit_hvps
            && left.det_hvps == right.det_hvps
            && left.det_levels == right.det_levels
            && left.det_panels == right.det_panels
            && left.index_hvps == right.index_hvps
            && match (left.index_margin, right.index_margin) {
                (None, None) => true,
                (Some((lg, lr)), Some((rg, rr))) => bits(lg, rg) && bits(lr, rr),
                _ => false,
            }
            && bits(left.spectrum_bar, right.spectrum_bar)
            && match (&left.carried_fallback, &right.carried_fallback) {
                (None, None) => true,
                (Some(left), Some(right)) => {
                    left.reason == right.reason
                        && left.forces == right.forces
                        && left.hvps == right.hvps
                }
                _ => false,
            }
            && bits(left.cosine_tail_fraction, right.cosine_tail_fraction)
            && bits(left.theta_star, right.theta_star)
            && bits(left.sigma, right.sigma)
            && same_bits(&left.coeff, &right.coeff)
            && left.dtn.is_none()
            && right.dtn.is_none()
            && left.newton.len() == right.newton.len()
            && left
                .newton
                .iter()
                .zip(&right.newton)
                .all(|(left, right)| same_iterate(left, right))
            && bits(left.morse_hessian_cond, right.morse_hessian_cond)
            && bits(left.morse_kink_schur, right.morse_kink_schur)
            && bits_opt(left.sector_dirichlet_cond, right.sector_dirichlet_cond)
            && bits_opt(left.sector_neumann_cond, right.sector_neumann_cond)
            && bits_opt(left.sector_kink_schur_abs, right.sector_kink_schur_abs)
            && left.map == right.map
            && left.amplitude_mode == right.amplitude_mode
            && bits(left.amplitude, right.amplitude)
    }

    fn sample_iterate(present: bool) -> NewtonIterate {
        NewtonIterate {
            iteration: 3,
            residual_norm: 1.25e-8,
            step_norm: 4.5e-3,
            step_metric: if present {
                StepMetric::CoefficientInfinity
            } else {
                StepMetric::ColdPath
            },
            krylov_iterations: 7,
            relative_residual: 2.5e-7,
            linear_residual: if present {
                LinearResidual::MinresEstimate
            } else {
                LinearResidual::True
            },
            line_search: present.then_some(0.5),
            trust_radius: present.then_some(1.25),
            accepted: present,
            tolerance: 1e-6,
            state_step_norm: -0.0,
            weighted_step_norm: 3.5,
            krylov_solver: present.then_some(KrylovSolver::Fgmres),
            krylov_final_relative_residual: present.then_some(1e-8),
        }
    }

    fn sample_rate(newton: Vec<NewtonIterate>) -> ColdRate {
        ColdRate {
            log_kappa: -0.0,
            bar: 5e-5,
            det_bar: 1e-6,
            continuum_estimate: Some(7e-7),
            product_change: None,
            unstable_bar: Some(4e-6),
            energy_bar: Some(6e-7),
            from_saddle: 0.0,
            force_noise: None,
            measured_noise: None,
            orbit_bar: 2e-6,
            roundoff_bar: 3e-7,
            symmetry_bar: 0.0,
            forces: 11,
            corner_forces: 0,
            at_corner: false,
            hvps: 13,
            action: 0.125,
            log_det: -1.5,
            phase: 0.25,
            log_rot: -0.75,
            linear: Some(true),
            log_2sinh: 0.5,
            b_int: 1.75,
            meeting: Some(0.75),
            curvature_jumps: Vec::new(),
            residual_norm: 1e-9,
            contraction_diagnostic: 2e-4,
            index_one_count: 1,
            index_products: 17,
            flow_index: Some(1),
            flow_hvps: Some(19),
            k_count: 2,
            rungs: 4,
            rejected: 1,
            doublings: 2,
            tangent_rejected: true,
            newton_steps: newton.len(),
            saddle_hvps: 3,
            orbit_hvps: 5,
            det_hvps: 7,
            det_levels: 2,
            det_panels: 8,
            index_hvps: 9,
            index_margin: Some((-0.0, 1e-9)),
            spectrum_bar: 4e-8,
            carried_fallback: Some(CarriedFallback {
                reason: "abandoned".to_string(),
                forces: 2,
                hvps: 4,
            }),
            cosine_tail_fraction: 0.01,
            theta_star: 1.0,
            sigma: 0.5,
            coeff: vec![-0.0, 0.5],
            dtn: None,
            newton,
            morse_hessian_cond: 12.0,
            morse_kink_schur: -3.0,
            sector_dirichlet_cond: Some(-0.0),
            sector_neumann_cond: Some(8.0),
            sector_kink_schur_abs: Some(0.125),
            map: ColdMap::Plain,
            amplitude_mode: AmplitudeMode::Envelope,
            amplitude: 0.25,
            at_nodes: Default::default(),
        }
    }

    fn varied_options<'a>() -> ColdOptions<'a> {
        ColdOptions {
            minimum_cosines: 12,
            grid_map: ColdGridMap::NearestPole,
            slope_rung: true,
            determinant: ColdDeterminant::ChirpLogDomain,
            certify: CertifyOptions {
                strict: true,
                jacobi_flow: true,
                feast_hill: false,
            },
            fluctuation: ColdFluctuation::DtnPanels,
            estimate: EstimatorOptions {
                fairgrieve_jepson: true,
            },
            principal_axes: true,
            curvature: ColdCurvature::Carried,
            trace: None,
            map: ColdMap::Plain,
            amplitude: AmplitudeMode::WeightedGram,
            amplitude_coefficient: -0.25,
            ln_kappa_target: LN_KAPPA_CERTIFICATION_BAR,
            rotors: ColdRotors::Same,
            noisy_forces: false,
        }
    }

    fn path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "sicd-{name}-{}-{}",
            std::process::id(),
            next_checkpoint_tmp()
        ))
    }

    fn write_sample(path: &Path, rates: &[ColdRate]) -> Result<(), SiError> {
        let masses = [1.0, -0.0];
        let x_ts = [0.25, -0.5];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: -0.0,
            molecule: true,
            periodic: true,
        };
        write_cold_ladder_checkpoint(
            &system,
            &[1.5, 2.5],
            ColdLadderRoute::BetaTangent,
            rates,
            &ColdCheckpoint {
                path,
                model_digest: b"model-a",
                options: varied_options(),
            },
        )
    }

    fn read_sample(path: &Path) -> Result<Vec<ColdRate>, SiError> {
        let masses = [1.0, -0.0];
        let x_ts = [0.25, -0.5];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: -0.0,
            molecule: true,
            periodic: true,
        };
        read_cold_ladder_checkpoint(
            &system,
            &[1.5, 2.5],
            ColdLadderRoute::BetaTangent,
            &ColdCheckpoint {
                path,
                model_digest: b"model-a",
                options: varied_options(),
            },
        )
    }

    #[test]
    fn crc32_matches_the_iso_hdlc_check_value() {
        // Regression pin of the ISO-HDLC / PNG check value for the ASCII
        // string "123456789". It is not an independent rate referee.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn a_sealed_prefix_round_trips_every_stored_bit() -> Result<(), SiError> {
        let rate = sample_rate(vec![sample_iterate(true), sample_iterate(false)]);
        let path = path("round");
        write_sample(&path, std::slice::from_ref(&rate))?;
        let stored = read_sample(&path)?;
        assert_eq!(stored.len(), 1);
        assert!(same_rate(&stored[0], &rate));
        let bytes = fs::read(&path).map_err(|err| SiError::runtime(format!("read: {err}")))?;
        assert_eq!(&bytes[..4], b"SICD");
        assert_eq!(
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            SICD_VERSION
        );
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn a_tampered_checkpoint_is_refused() -> Result<(), SiError> {
        let path = path("tamper");
        write_sample(&path, &[sample_rate(Vec::new())])?;
        let mut bytes = fs::read(&path).map_err(|err| SiError::runtime(format!("read: {err}")))?;
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&path, &bytes).map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_sample(&path) {
            Err(SiError::Runtime(text)) if text == "cold checkpoint checksum does not match" => {}
            other => return Err(SiError::runtime(format!("tamper returned {other:?}"))),
        }
        bytes[4] = bytes[4].wrapping_add(1);
        // The version word is inside the checksum. Restoring the payload bit
        // and changing only the version is still a checksum failure.
        bytes[last] ^= 0x01;
        fs::write(&path, &bytes).map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_sample(&path) {
            Err(SiError::Runtime(text)) if text == "cold checkpoint checksum does not match" => {}
            other => return Err(SiError::runtime(format!("version flip returned {other:?}"))),
        }
        bytes[0] = b'X';
        fs::write(&path, &bytes).map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_sample(&path) {
            Err(SiError::Runtime(text)) if text == "cold checkpoint magic is not SICD" => {}
            other => return Err(SiError::runtime(format!("magic returned {other:?}"))),
        }
        fs::write(&path, &bytes[..11]).map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_sample(&path) {
            Err(SiError::Runtime(text)) if text == "cold checkpoint file is truncated" => {}
            other => return Err(SiError::runtime(format!("truncated returned {other:?}"))),
        }
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn a_file_holds_only_the_default_target_and_rotors() -> Result<(), SiError> {
        let path = path("target");
        write_sample(&path, &[sample_rate(Vec::new())])?;
        let system = ColdSystem {
            masses: &[1.0, -0.0],
            x_ts: &[0.25, -0.5],
            e_ts: -1.25,
            molecule: false,
            periodic: false,
        };
        let looser = ColdOptions {
            ln_kappa_target: 1.0e-2,
            ..varied_options()
        };
        let any_rotors = ColdOptions {
            rotors: ColdRotors::Any,
            ..varied_options()
        };
        let before = fs::read(&path).map_err(|err| SiError::runtime(format!("read: {err}")))?;
        for (options, reason) in [
            (looser, "default target"),
            (any_rotors, "rotations of their saddle"),
        ] {
            let written = write_cold_ladder_checkpoint(
                &system,
                &[1.0],
                ColdLadderRoute::Independent,
                &[],
                &ColdCheckpoint {
                    path: &path,
                    model_digest: b"model",
                    options,
                },
            );
            match written {
                Err(SiError::Value(text)) if text.contains(reason) => {}
                other => return Err(SiError::runtime(format!("the write returned {other:?}"))),
            }
        }
        let after = fs::read(&path).map_err(|err| SiError::runtime(format!("read: {err}")))?;
        let _ = fs::remove_file(&path);
        assert_eq!(before, after);
        Ok(())
    }

    #[test]
    fn a_foreign_version_is_refused() -> Result<(), SiError> {
        let masses = [1.0];
        let x_ts = [0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut options = ColdOptions::default();
        let payload = encode_unchecked(
            b"model",
            &system,
            &options,
            ColdLadderRoute::Independent,
            &[1.0],
            &[],
        )?;
        let sealed = seal_version(9, &payload);
        let path = path("version");
        fs::write(&path, &sealed).map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Runtime(text))
                if text == "cold checkpoint version 9 is not 2, 11, 13, 15, 17, or 19" => {}
            other => return Err(SiError::runtime(format!("version returned {other:?}"))),
        }
        let _ = fs::remove_file(&path);
        Ok(())
    }

    /// Bit 1 of the Jacobi-flow flag is the FEAST Hill window.
    /// A resume that asks for the dense spectrum is a system mismatch.
    /// The displayed refusal is the checkpoint system check.
    #[test]
    fn a_feast_hill_prefix_keeps_the_gate() -> Result<(), SiError> {
        let masses = [1.0];
        let x_ts = [0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut feast = ColdOptions {
            certify: CertifyOptions {
                strict: false,
                jacobi_flow: false,
                feast_hill: true,
            },
            ..ColdOptions::default()
        };
        let rate = sample_rate(Vec::new());
        let path = path("feast-hill");
        write_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            std::slice::from_ref(&rate),
            &ColdCheckpoint {
                path: &path,
                model_digest: b"feast",
                options: feast.reborrow(false),
            },
        )?;
        let stored = match read_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"feast",
                options: feast.reborrow(false),
            },
        ) {
            Ok(stored) => stored,
            Err(err) => {
                let _ = fs::remove_file(&path);
                return Err(SiError::runtime(format!(
                    "a feast_hill prefix did not round-trip: {err}"
                )));
            }
        };
        if !(stored.len() == 1 && same_rate(&stored[0], &rate)) {
            let _ = fs::remove_file(&path);
            return Err(SiError::runtime(
                "a feast_hill prefix changed the stored rate",
            ));
        }
        match read_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"feast",
                options: ColdOptions::default(),
            },
        ) {
            Err(err @ SiError::Checkpoint(CheckpointRefusal::System))
                if err.to_string() == "cold checkpoint is for a different system" => {}
            other => {
                let _ = fs::remove_file(&path);
                return Err(SiError::runtime(format!(
                    "a feast_hill prefix accepted a dense resume, got {other:?}"
                )));
            }
        }
        let _ = fs::remove_file(&path);
        Ok(())
    }

    /// Version 19 keeps `feast_hill` in bit 1.
    /// A byte of 0 or 1 still resumes on the dense Hill default.
    #[test]
    fn the_prefix_module_note_keeps_a_feast_byte_on_version_19() {
        let header = include_str!("checkpoint.rs")
            .split("use std::fs::{self, File, OpenOptions};")
            .next()
            .expect("checkpoint.rs keeps its import");
        if header.contains("Version 13 stays.")
            || header.contains(
                "A byte of 0 or 1 from versions 2, 11 and 13 resumes on the dense Hill default.",
            )
        {
            panic!("the prefix module note repeats the version 13 feast sentence");
        }
        if !header.contains("A byte of 0 or 1 resumes on the dense Hill default.") {
            panic!("the prefix module note dropped the 0 or 1 dense resume");
        }
        if !header.contains("Bit 1 of the Jacobi-flow flag is [`CertifyOptions::feast_hill`].") {
            panic!("the prefix module note dropped the version 19 feast bit");
        }
        if !header.contains("From version 19 on") {
            panic!("the prefix module note dropped version 19");
        }
    }

    /// A version 17 file is the present one without the parts of each row. Version
    /// 15 lacks the field before them too, version 13 one more, and version 11 the
    /// one before that. Their rates say that what is missing is not known.
    #[test]
    fn an_older_file_reads_without_the_fields_that_it_lacks() -> Result<(), SiError> {
        let mut rate = sample_rate(vec![sample_iterate(true)]);
        rate.continuum_estimate = None;
        rate.linear = None;
        rate.meeting = None;
        rate.unstable_bar = None;
        rate.energy_bar = None;
        let path = path("v11");
        write_sample(&path, std::slice::from_ref(&rate))?;
        let bytes = fs::read(&path).map_err(|err| SiError::runtime(format!("read: {err}")))?;
        let (version, payload) = open_sealed(&bytes)?;
        let parts = 8 + parts::write(&rate).len();
        let end = payload.len() - parts;
        assert_eq!((version, &payload[end - 3..end]), (19, &[0, 0, 0][..]));
        rate.product_change = Some(Err(parts::NEVER_SAVED.to_string()));
        for (version, missing) in [(17, 0), (15, 1), (13, 2), (11, 3)] {
            let older = seal_version(version, &payload[..end - missing]);
            fs::write(&path, older).map_err(|err| SiError::runtime(format!("write: {err}")))?;
            let stored = read_sample(&path)?;
            assert!(
                stored.len() == 1 && same_rate(&stored[0], &rate),
                "{version}"
            );
        }
        let _ = fs::remove_file(&path);
        Ok(())
    }

    /// The bar of an older rate by shooting leaves out what the orbit's own unstable mode
    /// adds, and nothing in the file says how much that is.
    #[test]
    fn an_older_file_by_shooting_is_refused() -> Result<(), SiError> {
        let (masses, x_ts) = ([1.0], [0.0]);
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let path = path("v15-shooting");
        let checkpoint = ColdCheckpoint {
            path: &path,
            model_digest: b"model",
            options: ColdOptions::default(),
        };
        let route = ColdLadderRoute::Independent;
        let read = || read_cold_ladder_checkpoint(&system, &[1.0], route, &checkpoint);
        let mut rate = sample_rate(vec![]);
        write_cold_ladder_checkpoint(
            &system,
            &[1.0],
            route,
            std::slice::from_ref(&rate),
            &checkpoint,
        )?;
        assert!(same_rate(&read()?[0], &rate));
        rate.unstable_bar = None;
        rate.energy_bar = None;
        let parts = parts::write(&rate);
        let old_parts = parts::tests::without_unstable_bar(&parts);
        // Before there were any parts, and with a list that lacks this one.
        for (version, rates, answered) in [
            (17, vec![rate.clone()], false),
            (SICD_VERSION, vec![rate], false),
            (17, vec![], true),
        ] {
            write_cold_ladder_checkpoint(&system, &[1.0], route, &rates, &checkpoint)?;
            let bytes = fs::read(&path).map_err(|err| SiError::runtime(format!("read: {err}")))?;
            let (_, payload) = open_sealed(&bytes)?;
            let mut payload = payload[..payload.len() - rates.len() * (8 + parts.len())].to_vec();
            if version == SICD_VERSION {
                payload.extend((old_parts.len() as u64).to_le_bytes());
                payload.extend(&old_parts);
            }
            let older = seal_version(version, &payload);
            fs::write(&path, older).map_err(|err| SiError::runtime(format!("write: {err}")))?;
            match read() {
                Ok(rates) => assert!(answered && rates.is_empty()),
                Err(err) => {
                    assert!(!answered && err.to_string().contains("unstable"), "{err}");
                }
            }
        }
        let _ = fs::remove_file(&path);
        Ok(())
    }

    /// A develop SICD 2 file has the route tag where version 11 stores the map.
    /// Reading that tag as a map would call the default Chirp file Plain and
    /// drop the stations. Version 2 resumes on Chirp with a zero amplitude.
    #[test]
    fn a_version_2_file_keeps_its_stations_on_chirp() -> Result<(), SiError> {
        let masses = [1.0];
        let x_ts = [0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let options = ColdOptions::default();
        let rate = sample_rate(vec![sample_iterate(true)]);
        let mut legacy = Put { bytes: Vec::new() };
        write_identity(
            &mut legacy,
            b"model",
            &system,
            &options,
            ColdLadderRoute::Independent,
            &[1.0],
            false,
        )?;
        put_usize(&mut legacy, 1)?;
        legacy.u8(0);
        write_rate_body(&mut legacy, &rate, false)?;
        let stored = decode(
            &seal_version(SICD_VERSION_HISTORICAL, &legacy.bytes),
            b"model",
            &system,
            &options,
            ColdLadderRoute::Independent,
            &[1.0],
        )?;
        if stored.len() != 1
            || stored[0].log_kappa.to_bits() != rate.log_kappa.to_bits()
            || stored[0].coeff != rate.coeff
            || stored[0].map != ColdMap::Chirp
            || stored[0].amplitude_mode != AmplitudeMode::None
            || stored[0].amplitude.to_bits() != 0.0f64.to_bits()
        {
            return Err(SiError::runtime(
                "a version 2 checkpoint dropped the station or the Chirp default",
            ));
        }
        Ok(())
    }

    /// Lease file: version 2, `Independent`, `beta = 1`.
    ///
    /// The read resumes on Chirp with a zero amplitude and keeps the station.
    /// Plain with Envelope and a zero coefficient is the misread of the route tag.
    #[test]
    fn a_version_2_lease_checkpoint_keeps_chirp_none() -> Result<(), SiError> {
        let masses = [1.0];
        let x_ts = [0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let options = ColdOptions::default();
        let mut rate = sample_rate(vec![sample_iterate(true)]);
        rate.map = ColdMap::Chirp;
        rate.amplitude_mode = AmplitudeMode::None;
        rate.amplitude = 0.0;
        let mut legacy = Put { bytes: Vec::new() };
        write_identity(
            &mut legacy,
            b"model",
            &system,
            &options,
            ColdLadderRoute::Independent,
            &[1.0],
            false,
        )?;
        put_usize(&mut legacy, 1)?;
        legacy.u8(0);
        write_rate_body(&mut legacy, &rate, false)?;
        let stored = decode(
            &seal_version(SICD_VERSION_HISTORICAL, &legacy.bytes),
            b"model",
            &system,
            &options,
            ColdLadderRoute::Independent,
            &[1.0],
        );
        let stored = match stored {
            Ok(stored) => stored,
            Err(error) => {
                return Err(SiError::runtime(format!(
                    "a version 2 lease checkpoint returned {error:?}"
                )));
            }
        };
        let got = stored
            .first()
            .ok_or_else(|| SiError::runtime("a version 2 lease checkpoint returned no station"))?;
        if got.map == ColdMap::Plain
            && got.amplitude_mode == AmplitudeMode::Envelope
            && got.amplitude == 0.0
        {
            return Err(SiError::runtime(
                "a version 2 lease checkpoint was read as Plain/Envelope/0",
            ));
        }
        if stored.len() != 1
            || got.log_kappa.to_bits() != rate.log_kappa.to_bits()
            || got.coeff != rate.coeff
            || got.map != ColdMap::Chirp
            || got.amplitude_mode != AmplitudeMode::None
            || got.amplitude.to_bits() != 0.0f64.to_bits()
        {
            return Err(SiError::runtime(
                "a version 2 lease checkpoint dropped Chirp/None or the station",
            ));
        }
        Ok(())
    }

    #[test]
    fn a_mismatched_checkpoint_is_refused() -> Result<(), SiError> {
        let path = path("mismatch");
        write_sample(&path, &[sample_rate(Vec::new())])?;
        let masses = [1.0, -0.0];
        let x_ts = [0.25, -0.5];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: -0.0,
            molecule: true,
            periodic: true,
        };
        let mut options = varied_options();
        let betas = [1.5, 2.5];
        match read_cold_ladder_checkpoint(
            &system,
            &betas,
            ColdLadderRoute::BetaTangent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model-b",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Checkpoint(CheckpointRefusal::Model)) => {}
            other => return Err(SiError::runtime(format!("digest returned {other:?}"))),
        }
        let other_masses = [1.0, 0.0];
        let other = ColdSystem {
            masses: &other_masses,
            x_ts: &x_ts,
            e_ts: -0.0,
            molecule: true,
            periodic: true,
        };
        match read_cold_ladder_checkpoint(
            &other,
            &betas,
            ColdLadderRoute::BetaTangent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model-a",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Checkpoint(CheckpointRefusal::System)) => {}
            other => return Err(SiError::runtime(format!("sign bit returned {other:?}"))),
        }
        let mut loose = options.reborrow(false);
        loose.certify.strict = false;
        match read_cold_ladder_checkpoint(
            &system,
            &betas,
            ColdLadderRoute::BetaTangent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model-a",
                options: loose,
            },
        ) {
            Err(SiError::Checkpoint(CheckpointRefusal::System)) => {}
            other => return Err(SiError::runtime(format!("options returned {other:?}"))),
        }
        let mut without_flow = options.reborrow(false);
        without_flow.certify.jacobi_flow = false;
        match read_cold_ladder_checkpoint(
            &system,
            &betas,
            ColdLadderRoute::BetaTangent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model-a",
                options: without_flow,
            },
        ) {
            Err(SiError::Checkpoint(CheckpointRefusal::System)) => {}
            other => return Err(SiError::runtime(format!("jacobi flow returned {other:?}"))),
        }
        match read_cold_ladder_checkpoint(
            &system,
            &betas,
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model-a",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Value(text)) if text == "cold checkpoint route does not match" => {}
            other => return Err(SiError::runtime(format!("route returned {other:?}"))),
        }
        let next_beta = f64::from_bits(2.5f64.to_bits() + 1);
        match read_cold_ladder_checkpoint(
            &system,
            &[1.5, next_beta],
            ColdLadderRoute::BetaTangent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model-a",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Value(text)) if text == "cold checkpoint temperatures do not match" => {}
            other => return Err(SiError::runtime(format!("beta returned {other:?}"))),
        }
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn a_non_finite_rate_is_refused_and_leaves_the_file() -> Result<(), SiError> {
        let path = path("nan-rate");
        let masses = [1.0, -0.0];
        let x_ts = [0.25, -0.5];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: -0.0,
            molecule: true,
            periodic: true,
        };
        let noise = |size, allowed, target| {
            Some(ForceNoise {
                size,
                allowed,
                target,
            })
        };
        let spoiled = [
            ColdRate {
                log_kappa: f64::NAN,
                ..sample_rate(Vec::new())
            },
            ColdRate {
                product_change: Some(Ok(f64::NAN)),
                ..sample_rate(Vec::new())
            },
            ColdRate {
                energy_bar: Some(f64::INFINITY),
                ..sample_rate(Vec::new())
            },
            ColdRate {
                force_noise: noise(f64::NAN, 1.0, 1.0),
                ..sample_rate(Vec::new())
            },
            ColdRate {
                force_noise: noise(1.0, f64::INFINITY, 1.0),
                ..sample_rate(Vec::new())
            },
            ColdRate {
                measured_noise: noise(1.0, 1.0, f64::NAN),
                ..sample_rate(Vec::new())
            },
            ColdRate {
                from_saddle: f64::NAN,
                ..sample_rate(Vec::new())
            },
            ColdRate {
                curvature_jumps: vec![0.5, f64::NAN],
                ..sample_rate(Vec::new())
            },
        ];
        for (field, rate) in spoiled.into_iter().enumerate() {
            fs::write(&path, b"keep").map_err(|err| SiError::runtime(format!("write: {err}")))?;
            match write_cold_ladder_checkpoint(
                &system,
                &[1.5, 2.5],
                ColdLadderRoute::BetaTangent,
                std::slice::from_ref(&rate),
                &ColdCheckpoint {
                    path: &path,
                    model_digest: b"model-a",
                    options: varied_options(),
                },
            ) {
                Err(SiError::Numeric(NumericRefusal::NonFiniteStoredRate)) => {}
                other => {
                    return Err(SiError::runtime(format!(
                        "write nan returned {other:?} for the field {field}"
                    )))
                }
            }
            assert_eq!(
                fs::read(&path).map_err(|err| SiError::runtime(format!("read: {err}")))?,
                b"keep"
            );
            let payload = encode_unchecked(
                b"model-a",
                &system,
                &varied_options(),
                ColdLadderRoute::BetaTangent,
                &[1.5, 2.5],
                &[rate],
            )?;
            fs::write(&path, seal(&payload))
                .map_err(|err| SiError::runtime(format!("write: {err}")))?;
            match read_sample(&path) {
                Err(SiError::Numeric(NumericRefusal::NonFiniteStoredRate)) => {}
                other => {
                    return Err(SiError::runtime(format!(
                        "read nan returned {other:?} for the field {field}"
                    )))
                }
            }
        }
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn a_non_finite_temperature_or_mass_is_refused() -> Result<(), SiError> {
        let masses = [1.0];
        let x_ts = [0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let missing = path("absent");
        match write_cold_ladder_checkpoint(
            &system,
            &[f64::INFINITY],
            ColdLadderRoute::Independent,
            &[],
            &ColdCheckpoint {
                path: &missing,
                model_digest: b"model",
                options: ColdOptions::default(),
            },
        ) {
            Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("beta"),
            }) => {}
            other => return Err(SiError::runtime(format!("beta write returned {other:?}"))),
        }
        assert!(!missing.exists());
        let mut out = Put { bytes: Vec::new() };
        write_identity(
            &mut out,
            b"model",
            &system,
            &ColdOptions::default(),
            ColdLadderRoute::Independent,
            &[f64::NAN],
            true,
        )?;
        put_usize(&mut out, 0)?;
        let stored = path("nan-beta");
        fs::write(&stored, seal(&out.bytes))
            .map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &stored,
                model_digest: b"model",
                options: ColdOptions::default(),
            },
        ) {
            Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("beta"),
            }) => {}
            other => return Err(SiError::runtime(format!("beta read returned {other:?}"))),
        }
        let nan_masses = [f64::NAN];
        let nan_system = ColdSystem {
            masses: &nan_masses,
            ..system
        };
        match read_cold_ladder_checkpoint(
            &nan_system,
            &[1.0],
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &stored,
                model_digest: b"model",
                options: ColdOptions::default(),
            },
        ) {
            Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("mass"),
            }) => {}
            other => return Err(SiError::runtime(format!("mass returned {other:?}"))),
        }
        let _ = fs::remove_file(&stored);
        Ok(())
    }

    #[test]
    fn a_dtn_record_and_a_bad_row_are_refused() -> Result<(), SiError> {
        let path = path("dtn");
        fs::write(&path, b"keep").map_err(|err| SiError::runtime(format!("write: {err}")))?;
        let mut rate = sample_rate(Vec::new());
        rate.dtn = Some(DtnDet {
            raw: 0.0,
            estimate: 0.0,
            degree_gap: 0.0,
            degree_remainder: 0.0,
            sampling_remainder: 0.0,
            gauge_drift: 0.0,
            zero_mode_remainder: 0.0,
            roundoff: 0.0,
            products: 0,
            levels: 1,
            degree: 1,
            elements: 1,
            removed: 0,
            inertia: DtnInertia {
                bubble_negative: 0,
                dirichlet_pivot_negative: 0,
                neumann_pivot_negative: 0,
                dirichlet_complement_negative: 0,
                neumann_complement_negative: 0,
                gauged_schur_negative: 0,
                index: 1,
            },
            gauge: DtnGauge {
                tau_star: 0.25,
                d00_left: 0.0,
                d00_right: 0.0,
                dirichlet_residual: 0.0,
                neumann_residual: 0.0,
                dirichlet_curvature_error: 0.0,
                neumann_curvature_error: 0.0,
                dirichlet_schur: vec![0.5],
                gauged_schur_ln: 0.5_f64.ln(),
            },
        });
        let masses = [1.0];
        let x_ts = [0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut options = ColdOptions::default();
        match write_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &[rate],
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Runtime(text)) if text == DTN_RECORD_NOT_SEALED => {}
            other => return Err(SiError::runtime(format!("dtn write returned {other:?}"))),
        }
        assert_eq!(
            fs::read(&path).map_err(|err| SiError::runtime(format!("read: {err}")))?,
            b"keep"
        );
        let mut out = Put { bytes: Vec::new() };
        write_identity(
            &mut out,
            b"model",
            &system,
            &options,
            ColdLadderRoute::Independent,
            &[1.0],
            true,
        )?;
        put_usize(&mut out, 1)?;
        out.u8(2);
        fs::write(&path, seal(&out.bytes))
            .map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Runtime(text)) if text == "cold checkpoint row tag is unknown" => {}
            other => return Err(SiError::runtime(format!("row tag returned {other:?}"))),
        }
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn an_overflowing_newton_trace_is_refused_before_allocation() -> Result<(), SiError> {
        let masses = [1.0];
        let x_ts = [0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut options = ColdOptions::default();
        let mut rate = sample_rate(Vec::new());
        rate.continuum_estimate = None;
        rate.linear = None;
        rate.meeting = None;
        rate.unstable_bar = None;
        rate.energy_bar = None;
        let payload = encode_unchecked(
            b"model",
            &system,
            &options,
            ColdLadderRoute::Independent,
            &[1.0],
            std::slice::from_ref(&rate),
        )?;
        // Three tags and the parts follow the trace: neither the continuum estimate
        // nor whether the orbit is straight nor its ratio to another one is known.
        let end = payload.len() - 8 - parts::write(&rate).len();
        let trace = end - 11..end - 3;
        assert_eq!(&payload[trace.clone()], &0u64.to_le_bytes());
        let mut overflow = payload.clone();
        overflow[trace.clone()].copy_from_slice(&u64::MAX.to_le_bytes());
        let path = path("trace");
        fs::write(&path, seal(&overflow))
            .map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Checkpoint(CheckpointRefusal::Corrupt)) => {}
            other => return Err(SiError::runtime(format!("overflow returned {other:?}"))),
        }
        let more = payload.len() as u64;
        let mut exceeds = payload;
        exceeds[trace].copy_from_slice(&more.to_le_bytes());
        fs::write(&path, seal(&exceeds))
            .map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Checkpoint(CheckpointRefusal::Corrupt)) => {}
            other => return Err(SiError::runtime(format!("exceeds returned {other:?}"))),
        }
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn a_huge_declared_vector_length_is_refused_before_allocation() -> Result<(), SiError> {
        let masses = [1.0];
        let x_ts = [0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut options = ColdOptions::default();
        let mut payload = encode_unchecked(
            b"model",
            &system,
            &options,
            ColdLadderRoute::Independent,
            &[1.0],
            &[sample_rate(Vec::new())],
        )?;
        let mut marker = 2u64.to_le_bytes().to_vec();
        marker.extend_from_slice(&(-0.0f64).to_bits().to_le_bytes());
        marker.extend_from_slice(&0.5f64.to_bits().to_le_bytes());
        let at = payload
            .windows(marker.len())
            .position(|window| window == marker.as_slice())
            .ok_or_else(|| SiError::runtime("the coefficient length was not in the payload"))?;
        // 2^60 binary64 values occupy 2^63 bytes, one past `isize::MAX`.
        // `Vec::with_capacity` panics on that reservation.
        payload[at..at + 8].copy_from_slice(&(1u64 << 60).to_le_bytes());
        let path = path("huge");
        fs::write(&path, seal(&payload))
            .map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Checkpoint(CheckpointRefusal::Corrupt)) => {}
            other => return Err(SiError::runtime(format!("huge length returned {other:?}"))),
        }
        let mut rows = encode_unchecked(
            b"model",
            &system,
            &options,
            ColdLadderRoute::Independent,
            &[1.0],
            &[],
        )?;
        assert_eq!(&rows[rows.len() - 8..], &0u64.to_le_bytes());
        let n = rows.len();
        rows[n - 8..].copy_from_slice(&(1u64 << 60).to_le_bytes());
        fs::write(&path, seal(&rows)).map_err(|err| SiError::runtime(format!("write: {err}")))?;
        match read_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &ColdCheckpoint {
                path: &path,
                model_digest: b"model",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Checkpoint(CheckpointRefusal::Corrupt)) => {}
            other => {
                return Err(SiError::runtime(format!(
                    "huge row count returned {other:?}"
                )))
            }
        }
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn a_bad_path_or_a_long_station_list_writes_nothing() {
        let masses = [1.0];
        let x_ts = [0.0];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let mut options = ColdOptions::default();
        let rate = sample_rate(Vec::new());
        match write_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &[rate.clone(), rate],
            &ColdCheckpoint {
                path: Path::new("unused"),
                model_digest: b"model",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Value(text))
                if text == "cold checkpoint has more stations than temperatures" => {}
            other => panic!("station list returned {other:?}"),
        }
        match write_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &[],
            &ColdCheckpoint {
                path: Path::new(""),
                model_digest: b"model",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Value(text)) if text == "the checkpoint path is empty" => {}
            other => panic!("empty path returned {other:?}"),
        }
        let dir = std::env::temp_dir();
        match write_cold_ladder_checkpoint(
            &system,
            &[1.0],
            ColdLadderRoute::Independent,
            &[],
            &ColdCheckpoint {
                path: &dir,
                model_digest: b"model",
                options: options.reborrow(false),
            },
        ) {
            Err(SiError::Value(text)) if text == "the checkpoint path is a directory" => {}
            other => panic!("directory returned {other:?}"),
        }
    }
}
