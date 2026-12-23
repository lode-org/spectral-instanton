//! The ring polymer of `nonadiabatic_generalized` against an independent evaluation of
//! the same sum over terms, which starts from the published one. It has beads of equal
//! spacing, one dense Hessian for the whole ring, differences instead of derivatives by
//! the imaginary time, and its own integrals inside the bounds.

use spectral_instanton::ZarotiadisDoubleHarmonic;

#[path = "../src/bin/si_c1_bench/published.rs"]
mod published;

#[test]
fn an_independent_evaluation_gives_the_published_rate_and_that_of_the_ring_polymer() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for entry in &published::TABLE {
        // One surface with every kind of term, and one with few electronic ones.
        if ![1e-4, 0.25].contains(&entry.delta) {
            continue;
        }
        let row = published::row(&model, entry).expect("a path for every term that counts");
        println!("{row:#}");
        let value = |key: &str| row[key].as_f64().expect("a number");
        // The published rate has three digits.
        let digit = 10_f64.powf(entry.k_zr.log10().floor() - 2.0);
        let rate = value("k_zr_eight_terms");
        assert!(
            (rate - entry.k_zr).abs() <= 0.5 * digit,
            "{rate:e} is not {:e}",
            entry.k_zr
        );
        // Both have 300 beads. They differ in the spacing of the beads and in the
        // differences by the imaginary time, and both errors are of second order.
        let ratio = value("k_zr_all_factors") / value("rpi_k_zr");
        assert!((ratio - 1.0).abs() < 5e-4, "ratio {ratio}");
    }
}
