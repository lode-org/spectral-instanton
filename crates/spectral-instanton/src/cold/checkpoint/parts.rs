//! The tagged parts that end each rate in both checkpoint formats.
//!
//! A part is its tag (one byte), the length of its value (`u64`) and the value.
//! An empty value is a part that holds none. The writer puts down every part it
//! knows, also an empty one, so a tag that is not in the file means that the part
//! was never saved, and [`Parts::get`] keeps the two apart. A reader that depends
//! on such a part can refuse the rate or solve it again.
//!
//! A new field of [`ColdRate`] does not compile until [`write`] names it. It takes
//! the next free tag, and the versions of the files stay as they are. A tag is
//! never used for another field, and a tag that the reader does not know is
//! refused.

use super::require_finite_stored;
use crate::cold::{ColdRate, ForceNoise};
use crate::error::{CheckpointRefusal, SiError};

const PRODUCT_CHANGE: u8 = 1;
const ENERGY_BAR: u8 = 2;
const FORCE_NOISE: u8 = 3;
const MEASURED_NOISE: u8 = 4;
const FROM_SADDLE: u8 = 5;
const CURVATURE_JUMPS: u8 = 6;
const UNSTABLE_BAR: u8 = 7;
const CORNER_FORCES: u8 = 8;
const AT_CORNER: u8 = 9;
const KNOWN: [u8; 9] = [
    PRODUCT_CHANGE,
    ENERGY_BAR,
    FORCE_NOISE,
    MEASURED_NOISE,
    FROM_SADDLE,
    CURVATURE_JUMPS,
    UNSTABLE_BAR,
    CORNER_FORCES,
    AT_CORNER,
];

/// First byte of [`PRODUCT_CHANGE`]: a number follows, or why there is none.
const MEASURED: u8 = 0;
const FAILED: u8 = 1;

/// What [`ColdRate::product_change`] says where the file does not hold it.
pub(in crate::cold) const NEVER_SAVED: &str =
    "the checkpoint is older than this measurement, and it does not say how much of the bar is \
     noise of the forces or energies that do not fit them";

/// The parts of `rate`, each with its tag.
pub(in crate::cold) fn write(rate: &ColdRate) -> Vec<u8> {
    let ColdRate {
        product_change,
        energy_bar,
        force_noise,
        measured_noise,
        from_saddle,
        curvature_jumps,
        unstable_bar,
        corner_forces,
        at_corner,
        // No part of the rate, and too large for the file.
        at_nodes: _,
        // In the body of both formats, before the parts. The prefix file refuses
        // a rate with `dtn`.
        log_kappa: _,
        bar: _,
        det_bar: _,
        continuum_estimate: _,
        orbit_bar: _,
        roundoff_bar: _,
        symmetry_bar: _,
        forces: _,
        hvps: _,
        action: _,
        log_det: _,
        phase: _,
        log_rot: _,
        linear: _,
        meeting: _,
        log_2sinh: _,
        b_int: _,
        residual_norm: _,
        contraction_diagnostic: _,
        index_one_count: _,
        index_products: _,
        flow_index: _,
        flow_hvps: _,
        k_count: _,
        rungs: _,
        rejected: _,
        doublings: _,
        tangent_rejected: _,
        newton_steps: _,
        saddle_hvps: _,
        orbit_hvps: _,
        det_hvps: _,
        det_levels: _,
        det_panels: _,
        index_hvps: _,
        index_margin: _,
        spectrum_bar: _,
        carried_fallback: _,
        cosine_tail_fraction: _,
        theta_star: _,
        sigma: _,
        coeff: _,
        dtn: _,
        newton: _,
        morse_hessian_cond: _,
        morse_kink_schur: _,
        sector_dirichlet_cond: _,
        sector_neumann_cond: _,
        sector_kink_schur_abs: _,
        map: _,
        amplitude_mode: _,
        amplitude: _,
    } = rate;
    let mut out = Vec::new();
    put(&mut out, PRODUCT_CHANGE, &change_bytes(product_change));
    put(&mut out, ENERGY_BAR, &number_bytes(energy_bar.as_slice()));
    put(&mut out, FORCE_NOISE, &noise_bytes(*force_noise));
    put(&mut out, MEASURED_NOISE, &noise_bytes(*measured_noise));
    put(&mut out, FROM_SADDLE, &number_bytes(&[*from_saddle]));
    put(&mut out, CURVATURE_JUMPS, &number_bytes(curvature_jumps));
    let unstable = number_bytes(unstable_bar.as_slice());
    put(&mut out, UNSTABLE_BAR, &unstable);
    put(&mut out, CORNER_FORCES, &corner_forces.to_le_bytes());
    put(&mut out, AT_CORNER, &[u8::from(*at_corner)]);
    out
}

fn put(out: &mut Vec<u8>, tag: u8, value: &[u8]) {
    out.push(tag);
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value);
}

fn number_bytes(numbers: &[f64]) -> Vec<u8> {
    numbers
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn noise_bytes(noise: Option<ForceNoise>) -> Vec<u8> {
    noise.map_or_else(Vec::new, |noise| {
        let ForceNoise {
            size,
            allowed,
            target,
        } = noise;
        number_bytes(&[size, allowed, target])
    })
}

fn change_bytes(change: &Option<Result<f64, String>>) -> Vec<u8> {
    match change {
        None => Vec::new(),
        Some(Ok(size)) => [&[MEASURED], &size.to_le_bytes()[..]].concat(),
        Some(Err(reason)) => [&[FAILED], reason.as_bytes()].concat(),
    }
}

/// The parts of one stored rate.
#[derive(Default)]
pub(in crate::cold) struct Parts<'a>(Vec<(u8, &'a [u8])>);

impl<'a> Parts<'a> {
    /// The parts in `bytes`. `Parts::default()` are those of a file from before
    /// there were any.
    pub(in crate::cold) fn read(mut bytes: &'a [u8]) -> Result<Self, SiError> {
        let mut parts = Self::default();
        while let Some((&tag, rest)) = bytes.split_first() {
            if !KNOWN.contains(&tag) {
                return Err(SiError::runtime(format!(
                    "cold checkpoint holds a part with the tag {tag}, which this version does not \
                     know; a newer version wrote the file"
                )));
            }
            let (length, rest) = rest.split_first_chunk().ok_or_else(corrupt)?;
            let length = usize::try_from(u64::from_le_bytes(*length)).map_err(|_| corrupt())?;
            let (value, rest) = rest.split_at_checked(length).ok_or_else(corrupt)?;
            if parts.get(tag).is_some() {
                return Err(corrupt());
            }
            parts.0.push((tag, value));
            bytes = rest;
        }
        Ok(parts)
    }

    /// The value of a part, empty where it holds none. `None` where the part was
    /// never saved.
    fn get(&self, tag: u8) -> Option<&'a [u8]> {
        self.0
            .iter()
            .find(|(found, _)| *found == tag)
            .map(|(_, value)| *value)
    }

    /// Whether the file says what the orbit's own unstable mode adds to the bar. The bar
    /// of a rate by shooting is too small where it does not.
    pub(in crate::cold) fn has_unstable_bar(&self) -> bool {
        self.get(UNSTABLE_BAR).is_some()
    }

    /// Gives `rate` its parts. Without the one for its products `bar` can leave
    /// out an error of unknown size, and the rate says so.
    pub(in crate::cold) fn give_to(&self, rate: &mut ColdRate) -> Result<(), SiError> {
        rate.product_change = match self.get(PRODUCT_CHANGE) {
            None => Some(Err(NEVER_SAVED.to_string())),
            Some(value) => change_from(value)?,
        };
        // The bar holds these three, so a rate without them only does not say it.
        rate.energy_bar = match numbers(self.get(ENERGY_BAR))? {
            None => None,
            Some([size]) => Some(size),
        };
        rate.force_noise = noise_from(self.get(FORCE_NOISE))?;
        rate.measured_noise = noise_from(self.get(MEASURED_NOISE))?;
        // Without it an integral beside the orbit counts a jump of the energy twice.
        rate.from_saddle = numbers(self.get(FROM_SADDLE))?.map_or(0.0, |[size]| size);
        rate.unstable_bar = numbers(self.get(UNSTABLE_BAR))?.map(|[size]| size);
        // Without the first the estimate of the step error takes more points than it needs.
        // Without the second a row calls the error of its orbit noise of the forces.
        rate.corner_forces = match self.get(CORNER_FORCES) {
            None => 0,
            Some(value) => u64::from_le_bytes(value.try_into().map_err(|_| corrupt())?),
        };
        rate.at_corner = match self.get(AT_CORNER) {
            None | Some([0]) => false,
            Some([1]) => true,
            Some(_) => return Err(corrupt()),
        };
        // The search for a corner then has the lines past the turning points alone.
        rate.curvature_jumps = every_number(self.get(CURVATURE_JUMPS).unwrap_or_default())?;
        Ok(())
    }
}

fn corrupt() -> SiError {
    SiError::checkpoint(CheckpointRefusal::Corrupt)
}

/// The `N` finite numbers of a part as they were written, and `None` where it is empty
/// or not there.
fn numbers<const N: usize>(value: Option<&[u8]>) -> Result<Option<[f64; N]>, SiError> {
    let Some(value) = value.filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    let numbers = every_number(value)?.try_into();
    numbers.map(Some).map_err(|_| corrupt())
}

/// All finite numbers of a part as they were written.
fn every_number(value: &[u8]) -> Result<Vec<f64>, SiError> {
    let (words, rest) = value.as_chunks::<8>();
    if !rest.is_empty() {
        return Err(corrupt());
    }
    let numbers: Vec<f64> = words.iter().map(|word| f64::from_le_bytes(*word)).collect();
    numbers
        .iter()
        .copied()
        .try_for_each(require_finite_stored)?;
    Ok(numbers)
}

fn noise_from(value: Option<&[u8]>) -> Result<Option<ForceNoise>, SiError> {
    Ok(numbers(value)?.map(|[size, allowed, target]| ForceNoise {
        size,
        allowed,
        target,
    }))
}

fn change_from(value: &[u8]) -> Result<Option<Result<f64, String>>, SiError> {
    match value.split_first() {
        None => Ok(None),
        Some((&MEASURED, size)) => match numbers(Some(size))? {
            Some([size]) => Ok(Some(Ok(size))),
            None => Err(corrupt()),
        },
        Some((&FAILED, reason)) => match std::str::from_utf8(reason) {
            Ok(reason) => Ok(Some(Err(reason.to_string()))),
            Err(_) => Err(corrupt()),
        },
        Some(_) => Err(corrupt()),
    }
}

#[cfg(test)]
pub(in crate::cold) mod tests {
    use super::*;

    /// Gives `rate` a different value in every part.
    pub(in crate::cold) fn fill(rate: &mut ColdRate, change: Result<f64, String>) {
        let noise = |size: f64| ForceNoise {
            size,
            allowed: 2.0 * size,
            target: 3.0 * size,
        };
        rate.product_change = Some(change);
        rate.energy_bar = Some(1.25e-6);
        rate.force_noise = Some(noise(1.0e-7));
        rate.measured_noise = Some(noise(3.0e-8));
        rate.from_saddle = -7.5e-7;
        rate.curvature_jumps = vec![0.25, 0.75];
        rate.unstable_bar = Some(2.5e-6);
        rate.corner_forces = 5;
        rate.at_corner = true;
    }

    /// `parts` as a version wrote them that did not know that one.
    pub(in crate::cold) fn without_unstable_bar(parts: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for (tag, value) in Parts::read(parts).expect("parts").0 {
            if tag != UNSTABLE_BAR {
                put(&mut out, tag, value);
            }
        }
        out
    }

    /// A value whose tag is `tag`.
    fn part(tag: u8, value: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        put(&mut out, tag, value);
        out
    }

    fn refusal(bytes: &[u8]) -> String {
        match Parts::read(bytes) {
            Ok(_) => panic!("{bytes:?} was read"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn an_empty_part_is_not_one_that_was_never_saved() -> Result<(), SiError> {
        let bytes = part(ENERGY_BAR, &[]);
        let parts = Parts::read(&bytes)?;
        assert_eq!(parts.get(ENERGY_BAR), Some(&[][..]));
        assert_eq!(parts.get(PRODUCT_CHANGE), None);
        Ok(())
    }

    #[test]
    fn a_part_that_is_unknown_repeated_or_cut_is_refused() {
        let known = part(ENERGY_BAR, &1.0f64.to_le_bytes());
        let newer = [known.clone(), part(200, b"later")].concat();
        assert!(
            refusal(&newer).contains("the tag 200"),
            "{}",
            refusal(&newer)
        );
        let corrupt = corrupt().to_string();
        assert_eq!(refusal(&[known.clone(), known.clone()].concat()), corrupt);
        for length in 1..known.len() {
            assert_eq!(refusal(&known[..length]), corrupt);
        }
        let mut long = known;
        long[1..9].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(refusal(&long), corrupt);
    }

    #[test]
    fn a_value_of_the_wrong_form_is_refused() {
        let corrupt = corrupt().to_string();
        for value in [&[0u8; 7][..], &[0; 9], &[0; 16]] {
            let found = numbers::<1>(Some(value)).expect_err("not one number");
            assert_eq!(found.to_string(), corrupt);
        }
        let found = every_number(&[0; 9]).expect_err("a cut number");
        assert_eq!(found.to_string(), corrupt);
        assert!(every_number(&f64::NAN.to_le_bytes()).is_err());
        for value in [&[MEASURED][..], &[MEASURED, 0], &[FAILED, 0xff], &[7]] {
            let found = change_from(value).expect_err("no change");
            assert_eq!(found.to_string(), corrupt);
        }
    }
}
