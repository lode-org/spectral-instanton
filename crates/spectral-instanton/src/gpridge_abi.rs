//! Loads a gpridge library whose C ABI this crate was compared with.
//!
//! `gpr_abi_check` accepts the major version of its caller only, and this crate
//! works with two of them. 2.0 removed three functions of 1.30 that nothing
//! here calls. The other declarations of `gpr/capi/gpridge_c.h` stayed.

use std::ffi::c_int;
use std::path::Path;

use libloading::Library;

use crate::error::SiError;

/// The part of the C API that a caller uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Uses {
    /// `gpr_model_t`. 1.18 added the last field of its configuration.
    #[cfg_attr(not(feature = "gpridge"), allow(dead_code))]
    Model,
    /// `gpr_hgp_t`, new in 1.30.
    Hessians,
}

impl Uses {
    fn works_with(self, (major, minor): (c_int, c_int)) -> bool {
        let oldest = match self {
            Self::Model => 18,
            Self::Hessians => 30,
        };
        match major {
            1 => (oldest..=30).contains(&minor),
            2 => minor == 0,
            _ => false,
        }
    }

    fn versions(self) -> &'static str {
        match self {
            Self::Model => {
                "kind = \"gpridge\" works with C ABI 1.18 to 1.30 and 2.0 (gpridge 1.0.0 to 2.2.0)"
            }
            Self::Hessians => {
                "[surrogate] works with C ABI 2.0 (gpridge 2.0.0 to 2.2.0) and 1.30 (in no release)"
            }
        }
    }
}

/// The library at `path`, refused before any other call when its C ABI is not
/// one that `uses` works with.
pub(crate) fn open(path: &Path, uses: Uses) -> Result<Library, SiError> {
    let named = |error: libloading::Error| {
        SiError::runtime(format!("gpridge C API {}: {error}", path.display()))
    };
    let mut version = (0, 0);
    // SAFETY: `gpr_abi_version` has this signature in every version.
    let library = unsafe {
        let library = Library::new(path).map_err(named)?;
        let read = *library
            .get::<unsafe extern "C" fn(*mut c_int, *mut c_int)>(b"gpr_abi_version\0")
            .map_err(named)?;
        read(&mut version.0, &mut version.1);
        library
    };
    if uses.works_with(version) {
        return Ok(library);
    }
    Err(SiError::runtime(format!(
        "the gpridge library {} has C ABI {}.{}: {}",
        path.display(),
        version.0,
        version.1,
        uses.versions()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_compared_versions_are_accepted() {
        for (version, model, hessians) in [
            ((0, 30), false, false),
            ((1, 17), false, false),
            ((1, 18), true, false),
            ((1, 29), true, false),
            ((1, 30), true, true),
            ((1, 31), false, false),
            ((2, 0), true, true),
            ((2, 1), false, false),
            ((3, 0), false, false),
        ] {
            assert_eq!(Uses::Model.works_with(version), model, "{version:?}");
            assert_eq!(Uses::Hessians.works_with(version), hessians, "{version:?}");
        }
    }

    #[test]
    fn a_library_without_the_c_api_is_named() {
        let missing = Path::new("/nonexistent/libgpridge.so");
        let refused = open(missing, Uses::Hessians).expect_err("no file");
        assert!(refused.to_string().contains("/nonexistent/libgpridge.so"));
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_installed_library_is_accepted() {
        let library = std::env::var_os("GPR_CAPI").expect("GPR_CAPI");
        for uses in [Uses::Model, Uses::Hessians] {
            open(Path::new(&library), uses).expect("a version that works");
        }
    }
}
