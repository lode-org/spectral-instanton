/// The prefix format note names version 19 and keeps the FEAST bit.
/// A byte of 0 or 1 still resumes on the dense Hill default.
#[test]
fn the_prefix_format_note_keeps_feast_on_version_19() {
    let note = include_str!("../src/cold/checkpoint.rs");
    let header = note
        .split("use std::fs::{self, File, OpenOptions};")
        .next()
        .expect("checkpoint.rs keeps its import");
    if header.contains("Version 13 stays.") {
        panic!("the prefix format note repeats that version 13 stays");
    }
    if !header.contains("SICD version 19.") {
        panic!("the prefix format note dropped version 19");
    }
    if !header.contains("Bit 1 of the Jacobi-flow flag is [`CertifyOptions::feast_hill`].") {
        panic!("the prefix format note dropped the FEAST bit");
    }
    if !header.contains("A byte of 0 or 1 resumes on the dense Hill default.") {
        panic!("the prefix format note dropped the dense resume of a 0 or 1 byte");
    }
}
