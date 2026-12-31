use std::path::PathBuf;

use spectral_instanton::{
    cbe_masses, cold_ln_kappa_with_options, pre_codata_kelvin, CbePes, ColdOptions, ColdSystem,
    Pes, KB_DEFAULT,
};

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn fairgrieve_jepson_agrees_with_cbe_150k_and_100k_in_referee_intervals() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open_located().expect("open libcbe.so");
    let bytes =
        std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("read cbe_saddle_x.f64");
    let x_ts: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|c| {
            let mut a = [0u8; 8];
            a.copy_from_slice(c);
            f64::from_le_bytes(a)
        })
        .collect();
    let masses = cbe_masses();
    let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: true,
        periodic: false,
    };
    let strict_fj = || {
        let mut options = ColdOptions::default().with_fairgrieve_jepson(true);
        options.certify.strict = true;
        options
    };
    let strict_rem = || {
        let mut options = ColdOptions::default();
        options.certify.strict = true;
        options
    };

    let beta_150 = 1.0 / (KB_DEFAULT * pre_codata_kelvin(150.0));
    let rem_150 =
        cold_ln_kappa_with_options(&mut pes, &system, beta_150, strict_rem()).expect("150 K rem");
    let fj_150 =
        cold_ln_kappa_with_options(&mut pes, &system, beta_150, strict_fj()).expect("150 K FJ");
    assert_eq!(fj_150.index_one_count, 1);
    assert!(fj_150.morse_kink_schur > 0.0);
    let fj_neumann = fj_150
        .sector_neumann_cond
        .expect("the Störmer path records a Neumann condition");
    let rem_neumann = rem_150
        .sector_neumann_cond
        .expect("the Störmer path records a Neumann condition");
    assert!(fj_neumann < rem_neumann);
    assert!(
        (11.4502300..=11.4502302).contains(&fj_150.log_kappa),
        "150 K ln kappa {}",
        fj_150.log_kappa
    );

    let beta_100 = 1.0 / (KB_DEFAULT * pre_codata_kelvin(100.0));
    let fj_100 =
        cold_ln_kappa_with_options(&mut pes, &system, beta_100, strict_fj()).expect("100 K FJ");
    assert_eq!(fj_100.index_one_count, 1);
    assert!(fj_100.morse_kink_schur > 0.0);
    assert!(
        (28.5439126..=28.5439128).contains(&fj_100.log_kappa),
        "100 K ln kappa {}",
        fj_100.log_kappa
    );
}
