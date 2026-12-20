//! LI-NEB parameters resolved through rgconf.
//!
//! [`resolve_lineb_ini`] follows `resolve_lineb_ini_fields`: profile
//! [`Profile::EonLegacyIni`] and the lineb-scoped INI parser.
//! [`resolve_lineb_toml`] follows `resolve_toml_fields`: profile
//! [`Profile::RgconfCanonical`] and a TOML merge. The Rust crate exposes those
//! steps on [`Resolver`]; it does not export the Python names as Rust functions.

use std::fmt;

use rgconf::{ConfigLayer, ParamValue, Profile, Resolution, Resolver};

use crate::units::KB_EV;
use crate::workflow::KbConvention;

/// rgconf schema default for `lineb.boltzmann`, CODATA 2018 k_B in eV/K.
const CODATA_2018_EV_PER_K: f64 = 8.617333262145177e-5;
/// Pre-CODATA k_B in eV/K.
const PRE_CODATA_EV_PER_K: f64 = 8.6173324e-5;
/// Relative window that joins the schema default with [`KB_EV`] and leaves
/// the pre-CODATA constant outside that window.
const KB_RELATIVE_TOLERANCE: f64 = 1e-9;

/// Resolved LI-NEB parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct RgconfLinebParams {
    /// Tunneling energy in eV (`lineb.energyEv`). Unset resolves to 0.
    pub energy_ev: f64,
    /// Bead count (`lineb.beads`). 0 is the path; 2 or more is a rate.
    pub beads: u32,
    /// Boltzmann constant in eV/K (`lineb.boltzmann`).
    pub boltzmann_ev_per_k: f64,
    /// Resolved `lineb.hbar` (eOn kHbar, eV^0.5 amu^0.5 Angstrom).
    pub hbar_ev_fs: f64,
    /// Molecular alignment (`lineb.molecular`).
    pub molecular: bool,
    /// CODATA 2018 or pre-CODATA, from [`Self::boltzmann_ev_per_k`].
    pub kb_convention: KbConvention,
}

/// Failure while resolving a lineb document.
#[derive(Debug)]
pub enum ConfError {
    /// rgconf rejected the document.
    Resolve(rgconf::Error),
    /// A required lineb field was missing or had the wrong type.
    Field { key: &'static str, detail: String },
    /// `lineb.boltzmann` matched neither CODATA 2018 nor the pre-CODATA constant.
    Boltzmann { value: f64 },
}

impl From<rgconf::Error> for ConfError {
    fn from(err: rgconf::Error) -> Self {
        Self::Resolve(err)
    }
}

impl fmt::Display for ConfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Resolve(err) => write!(f, "{err}"),
            Self::Field { key, detail } => write!(f, "{key}: {detail}"),
            Self::Boltzmann { value } => write!(
                f,
                "lineb.boltzmann {value} is neither CODATA 2018 ({CODATA_2018_EV_PER_K}) nor pre-CODATA ({PRE_CODATA_EV_PER_K})"
            ),
        }
    }
}

impl std::error::Error for ConfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Resolve(err) => Some(err),
            Self::Field { .. } | Self::Boltzmann { .. } => None,
        }
    }
}

/// Resolve a host `[Lineb]` INI on [`Profile::EonLegacyIni`].
///
/// # Errors
///
/// Returns [`ConfError::Resolve`] when rgconf rejects the text, [`ConfError::Field`]
/// when a lineb slot is missing or mistyped, and [`ConfError::Boltzmann`] when
/// `lineb.boltzmann` is neither CODATA 2018 nor pre-CODATA.
pub fn resolve_lineb_ini(ini_text: &str, path: &str) -> Result<RgconfLinebParams, ConfError> {
    let mut resolver = Resolver::new(Profile::EonLegacyIni);
    resolver.merge_assignments(
        ConfigLayer::JobConfigFile,
        rgconf::input::parse_lineb_ini(ini_text, path)?,
    )?;
    from_resolution(&resolver.resolve()?)
}

/// Resolve canonical TOML on [`Profile::RgconfCanonical`].
///
/// # Errors
///
/// Same as [`resolve_lineb_ini`].
pub fn resolve_lineb_toml(toml_text: &str, path: &str) -> Result<RgconfLinebParams, ConfError> {
    let mut resolver = Resolver::new(Profile::RgconfCanonical);
    if !toml_text.is_empty() {
        resolver.merge_toml(ConfigLayer::JobConfigFile, toml_text, path)?;
    }
    from_resolution(&resolver.resolve()?)
}

fn from_resolution(resolution: &Resolution) -> Result<RgconfLinebParams, ConfError> {
    let boltzmann_ev_per_k = float_of(resolution, "lineb.boltzmann")?;
    Ok(RgconfLinebParams {
        energy_ev: float_of(resolution, "lineb.energyEv")?,
        beads: uint_of(resolution, "lineb.beads")?,
        boltzmann_ev_per_k,
        hbar_ev_fs: float_of(resolution, "lineb.hbar")?,
        molecular: bool_of(resolution, "lineb.molecular")?,
        kb_convention: kb_convention(boltzmann_ev_per_k)?,
    })
}

fn kb_convention(value: f64) -> Result<KbConvention, ConfError> {
    if same_constant(value, PRE_CODATA_EV_PER_K) {
        Ok(KbConvention::PreCodata)
    } else if same_constant(value, CODATA_2018_EV_PER_K) || same_constant(value, KB_EV) {
        Ok(KbConvention::Codata2018)
    } else {
        Err(ConfError::Boltzmann { value })
    }
}

fn same_constant(left: f64, right: f64) -> bool {
    if !left.is_finite() || !right.is_finite() {
        return false;
    }
    let scale = left.abs().max(right.abs());
    (left - right).abs() <= scale * KB_RELATIVE_TOLERANCE
}

fn float_of(resolution: &Resolution, key: &'static str) -> Result<f64, ConfError> {
    match &resolution.require(key)?.value {
        ParamValue::Float(number) => Ok(*number),
        ParamValue::Int(number) => Ok(*number as f64),
        ParamValue::Uint(number) => Ok(*number as f64),
        other => Err(ConfError::Field {
            key,
            detail: format!("expected a float, found {other}"),
        }),
    }
}

fn uint_of(resolution: &Resolution, key: &'static str) -> Result<u32, ConfError> {
    let wide = match &resolution.require(key)?.value {
        ParamValue::Uint(number) => *number,
        ParamValue::Int(number) if *number >= 0 => *number as u64,
        other => {
            return Err(ConfError::Field {
                key,
                detail: format!("expected an unsigned count, found {other}"),
            });
        }
    };
    u32::try_from(wide).map_err(|_| ConfError::Field {
        key,
        detail: format!("value {wide} does not fit u32"),
    })
}

fn bool_of(resolution: &Resolution, key: &'static str) -> Result<bool, ConfError> {
    match &resolution.require(key)?.value {
        ParamValue::Bool(bit) => Ok(*bit),
        other => Err(ConfError::Field {
            key,
            detail: format!("expected a bool, found {other}"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lineb_ini_resolves_explicit_fields_and_pre_codata() {
        let ini = "\
[Lineb]
energy = 0.4
beads = 8
molecular = true
hbar = 0.07
boltzmann = 8.6173324e-5
";
        let params = resolve_lineb_ini(ini, "lineb.ini").expect("lineb ini");
        assert_eq!(params.energy_ev.to_bits(), 0.4_f64.to_bits());
        assert_eq!(params.beads, 8);
        assert!(params.molecular);
        assert_eq!(params.hbar_ev_fs.to_bits(), 0.07_f64.to_bits());
        assert_eq!(
            params.boltzmann_ev_per_k.to_bits(),
            PRE_CODATA_EV_PER_K.to_bits()
        );
        assert_eq!(params.kb_convention, KbConvention::PreCodata);
    }

    #[test]
    fn canonical_toml_resolves_lineb_fields() {
        let toml = "\
[lineb]
energyEv = 0.5
beads = 12
molecular = true
hbar = 0.08
boltzmann = 8.617333262e-5
";
        let params = resolve_lineb_toml(toml, "lineb.toml").expect("lineb toml");
        assert_eq!(params.energy_ev.to_bits(), 0.5_f64.to_bits());
        assert_eq!(params.beads, 12);
        assert!(params.molecular);
        assert_eq!(params.hbar_ev_fs.to_bits(), 0.08_f64.to_bits());
        assert_eq!(params.boltzmann_ev_per_k.to_bits(), KB_EV.to_bits());
        assert_eq!(params.kb_convention, KbConvention::Codata2018);
    }

    #[test]
    fn rgconf_default_boltzmann_is_codata_2018() {
        for (params, path) in [
            (
                resolve_lineb_ini("", "defaults.ini").expect("ini defaults"),
                "defaults.ini",
            ),
            (
                resolve_lineb_toml("", "defaults.toml").expect("toml defaults"),
                "defaults.toml",
            ),
        ] {
            assert_eq!(
                params.boltzmann_ev_per_k.to_bits(),
                CODATA_2018_EV_PER_K.to_bits(),
                "{path}"
            );
            assert_eq!(params.kb_convention, KbConvention::Codata2018, "{path}");
            assert_eq!(
                params.hbar_ev_fs.to_bits(),
                0.06465415129579072_f64.to_bits(),
                "{path}"
            );
            assert_eq!(params.energy_ev, 0.0, "{path}");
            assert_eq!(params.beads, 0, "{path}");
            assert!(!params.molecular, "{path}");
        }
    }

    #[test]
    fn invalid_lineb_parameter_is_returned() {
        let ini = resolve_lineb_ini("[Lineb]\nbeads = 1\n", "bad.ini").unwrap_err();
        let ini_text = ini.to_string();
        assert!(ini_text.contains("lineb.beads"), "{ini_text}");
        assert!(std::error::Error::source(&ini).is_some());

        let toml = resolve_lineb_toml("[lineb]\nbeads = 1\n", "bad.toml").unwrap_err();
        let toml_text = toml.to_string();
        assert!(toml_text.contains("lineb.beads"), "{toml_text}");
    }
}
