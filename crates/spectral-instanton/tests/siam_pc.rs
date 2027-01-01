//! Integration regressions for the `siam-pc` cold-orbit path on `origin/develop`.
//!
//! Every calculation runs through a [`Pes`] wrapper that forbids `deriv >= 2`
//! (dense Hessians), forcing all orbit, index, and determinant stages to use
//! forces (`deriv <= 1`) and directional HVPs only. Pre-CODATA referee checks
//! evaluate at [`pre_codata_kelvin`] matching the 2014 `k_B` referees, while
//! CODATA 2018 runs cover proton, CBE, and real `H+CH4` (`CbePes`)
//! `300/150 K` arms. Exact develop/head parity and HVP savings are measured
//! by the gate probes rather than encoded as machine-specific count literals.

use std::path::PathBuf;
use std::sync::Mutex;

use spectral_instanton::{
    cbe_masses, cold_ln_kappa, cold_ln_kappa_with_options, coupled_masses, pre_codata_kelvin,
    CbePes, ColdGridMap, ColdOptions, ColdRate, ColdSystem, CoupledWell, DirectionalProduct, Pes,
    PesDeriv, Phase, SiError, TaylorRefusal, KB_DEFAULT, LN_KAPPA_CERTIFICATION_BAR,
};

static CBE_TEST_LOCK: Mutex<()> = Mutex::new(());

struct HvpOnlyPes<P> {
    inner: P,
}

impl<P: Pes> Pes for HvpOnlyPes<P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert!(
            deriv < 2,
            "siam-pc path must not request dense Hessians (got deriv={deriv})"
        );
        let mut out = self.inner.evaluate(xs, n_geom, n_dof, deriv);
        out.hessian = None;
        out
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.inner.product(x, v)
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.inner.directional(x, v)
    }

    fn taylor_jet(
        &mut self,
        x: &[f64],
        v: &[f64],
        order: usize,
    ) -> Result<Vec<maryada::Interval>, TaylorRefusal> {
        self.inner.taylor_jet(x, v, order)
    }

    fn set_phase(&mut self, phase: Phase) {
        self.inner.set_phase(phase);
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.inner.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.inner.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<spectral_instanton::RigidSymmetry, spectral_instanton::SiError> {
        self.inner.rigid_symmetry(x, masses)
    }
}

fn read_le_f64(path: &std::path::Path) -> Result<Vec<f64>, SiError> {
    let bytes = std::fs::read(path)
        .map_err(|error| SiError::runtime(format!("failed to read {}: {error}", path.display())))?;
    if bytes.len() % 8 != 0 {
        return Err(SiError::value("saddle file must hold complete f64 words"));
    }
    Ok(bytes
        .chunks_exact(8)
        .map(|chunk| {
            let mut array = [0u8; 8];
            array.copy_from_slice(chunk);
            f64::from_le_bytes(array)
        })
        .collect())
}

fn assert_rate_certified(label: &str, rate: &ColdRate) {
    let orbit_budget = 0.5 * LN_KAPPA_CERTIFICATION_BAR;
    let parts = rate.det_bar + rate.orbit_bar + rate.roundoff_bar + rate.symmetry_bar;
    // The certification bar does not limit the part of the orbit's unstable mode.
    let limited = parts + rate.energy_bar.unwrap_or(0.0);
    assert!(
        rate.bar.is_finite() && limited <= LN_KAPPA_CERTIFICATION_BAR,
        "{label}: bar {} is non-finite, or {limited} of it exceeds {LN_KAPPA_CERTIFICATION_BAR:.3e}",
        rate.bar
    );
    // The parts that the target does not limit are added one after the other, and each of
    // these sums is rounded up.
    let own = [rate.unstable_bar, rate.energy_bar];
    let (mut least, mut most) = (parts, parts);
    for part in own.into_iter().flatten() {
        assert!(part > 0.0, "{label}: {own:?}");
        (least, most) = (least + part, (most + part).next_up());
    }
    assert!(
        (least..=most).contains(&rate.bar),
        "{label}: bar {} is not the sum of {parts} and {own:?}",
        rate.bar
    );
    assert_eq!(rate.orbit_bar, orbit_budget);
    assert!(rate.det_bar >= 0.0 && rate.roundoff_bar >= 0.0 && rate.symmetry_bar >= 0.0);
    assert!(rate.residual_norm <= orbit_budget);
    assert!(rate.contraction_diagnostic <= orbit_budget);
}

fn assert_rate_matches_referee(label: &str, rate: &ColdRate, referee: f64) {
    assert_rate_certified(label, rate);
    let distance = (rate.log_kappa - referee).abs();
    assert!(
        distance <= LN_KAPPA_CERTIFICATION_BAR,
        "{label}: ln_kappa {} vs referee {referee} (|gap| {distance:.3e} > {LN_KAPPA_CERTIFICATION_BAR:.3e})",
        rate.log_kappa
    );
    assert!(
        distance <= rate.bar,
        "{label}: ln_kappa {} vs referee {referee} (|gap| {distance:.3e} > bar {:.3e})",
        rate.log_kappa,
        rate.bar
    );
}

#[test]
fn proton_warm_and_moderate_rates_match_referees_and_certify_codata2018() -> Result<(), SiError> {
    let masses = coupled_masses();
    let x_ts = vec![0.0, 0.0];
    let mut pes = HvpOnlyPes {
        inner: CoupledWell::new(1.0),
    };
    let e_ts = pes.evaluate(&x_ts, 1, 2, 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    };

    let cases = [
        (150.0, 1114.397094521986),
        (100.0, 2150.6218435445658),
        (50.0, 5274.948415490536),
    ];
    for (temperature, referee) in cases {
        let beta_2014 = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
        let rate_2014 = cold_ln_kappa(&mut pes, &system, beta_2014)?;
        assert_rate_matches_referee(
            &format!("proton {temperature} K (pre-CODATA)"),
            &rate_2014,
            referee,
        );

        let beta_2018 = 1.0 / (KB_DEFAULT * temperature);
        let rate_2018 = cold_ln_kappa(&mut pes, &system, beta_2018)?;
        let label = format!("proton {temperature} K (CODATA 2018)");
        assert_rate_certified(&label, &rate_2018);
    }
    Ok(())
}

#[test]
fn proton_twenty_and_ten_kelvin_match_referees() -> Result<(), SiError> {
    let masses = coupled_masses();
    let x_ts = vec![0.0, 0.0];
    let mut pes = HvpOnlyPes {
        inner: CoupledWell::new(1.0),
    };
    let e_ts = pes.evaluate(&x_ts, 1, 2, 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    };

    for (temperature, referee) in [
        (20.0, 14_647.750_782_643_44),
        (10.0, 30_268.254_155_744_762),
    ] {
        let beta_2014 = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
        let rate_2014 = cold_ln_kappa(&mut pes, &system, beta_2014)?;
        assert_rate_matches_referee(
            &format!("proton {temperature} K (pre-CODATA)"),
            &rate_2014,
            referee,
        );

        let beta_2018 = 1.0 / (KB_DEFAULT * temperature);
        let rate_2018 = cold_ln_kappa(&mut pes, &system, beta_2018)?;
        assert_rate_certified(&format!("proton {temperature} K (CODATA 2018)"), &rate_2018);
    }
    Ok(())
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn cbe_rates_match_referees_and_refuse_50k() -> Result<(), SiError> {
    let _serial = CBE_TEST_LOCK
        .lock()
        .map_err(|_| SiError::runtime("CBE test lock was poisoned"))?;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = HvpOnlyPes {
        inner: CbePes::open_located()?,
    };
    let x_ts = read_le_f64(&root.join("testdata/cbe_saddle_x.f64"))?;
    let masses = cbe_masses();
    let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: true,
        periodic: false,
    };

    for (temperature, referee) in [(150.0, 11.45022621209), (100.0, 28.543903951198)] {
        let beta_2014 = 1.0 / (KB_DEFAULT * pre_codata_kelvin(temperature));
        let rate_2014 = cold_ln_kappa(&mut pes, &system, beta_2014)?;
        assert_rate_matches_referee(
            &format!("cbe {temperature} K (pre-CODATA)"),
            &rate_2014,
            referee,
        );

        let beta_2018 = 1.0 / (KB_DEFAULT * temperature);
        let rate_2018 = cold_ln_kappa(&mut pes, &system, beta_2018)?;
        let label = format!("cbe {temperature} K (CODATA 2018)");
        assert_rate_certified(&label, &rate_2018);
    }

    let beta_50 = 1.0 / (KB_DEFAULT * 50.0);
    match cold_ln_kappa(&mut pes, &system, beta_50) {
        Err(SiError::Index {
            expected: 1,
            found: 3,
            ..
        }) => Ok(()),
        Err(other) => Err(SiError::runtime(format!(
            "cbe 50 K expected index refusal, got {other}"
        ))),
        Ok(rate) => Err(SiError::runtime(format!(
            "cbe 50 K unexpectedly returned {}",
            rate.log_kappa
        ))),
    }
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn h_ch4_real_system_300k_and_150k_cover_both_maps() -> Result<(), SiError> {
    let _serial = CBE_TEST_LOCK
        .lock()
        .map_err(|_| SiError::runtime("CBE test lock was poisoned"))?;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = HvpOnlyPes {
        inner: CbePes::open_located()?,
    };
    let x_ts = read_le_f64(&root.join("testdata/cbe_saddle_x.f64"))?;
    let masses = cbe_masses();
    let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: true,
        periodic: false,
    };

    for (temperature, referee) in [(300.0, 2.2734291389982495), (150.0, 11.45022621209)] {
        let beta = 1.0 / (KB_DEFAULT * temperature);
        let kinetic = cold_ln_kappa_with_options(
            &mut pes,
            &system,
            beta,
            ColdOptions {
                grid_map: ColdGridMap::KineticMoments,
                ..ColdOptions::default()
            },
        )?;
        let decay = cold_ln_kappa_with_options(
            &mut pes,
            &system,
            beta,
            ColdOptions {
                grid_map: ColdGridMap::CosineDecay,
                ..ColdOptions::default()
            },
        )?;

        let label_kinetic = format!("H+CH4 {temperature} K (KineticMoments)");
        let label_decay = format!("H+CH4 {temperature} K (CosineDecay)");
        assert_rate_matches_referee(&label_kinetic, &kinetic, referee);
        assert_rate_matches_referee(&label_decay, &decay, referee);
        assert!(
            decay.hvps < kinetic.hvps && decay.forces < kinetic.forces,
            "H+CH4 {temperature} K CosineDecay did not save both HVPs and forces over KineticMoments"
        );
    }
    Ok(())
}
