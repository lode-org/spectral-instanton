use std::path::Path;

/// The shipped H + CH4 configuration, readable from any folder. It names
/// `build/libcbe.so`, which is there only after a build by hand, so the library
/// comes from the search that puts the one of `cbe-surface` first.
pub fn h_ch4_cbe_example() -> String {
    const SHIPPED_LIBRARY: &str = "\"../../../../build/libcbe.so\"";
    let shipped = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/config");
    let text = std::fs::read_to_string(shipped.join("h-ch4-cbe.toml")).expect("read config");
    assert!(text.contains(SHIPPED_LIBRARY), "{text}");
    let library = spectral_instanton::locate_cbe_library().expect("libcbe");
    text.replace(SHIPPED_LIBRARY, &format!("\"{}\"", library.display()))
        .replace("\"../", &format!("\"{}/../", shipped.display()))
}
