use std::path::PathBuf;

use spectral_instanton::{
    cbe_masses, cosine_path, kinetic_integrals, pre_codata_kelvin, quadrature_self_check,
    spectral_kappa, spectral_splitting, CbePes, DirectionalProduct, DoubleWell, Pes, PesDeriv,
    Phase, SiError, HESS_STEP, KB_DEFAULT,
};

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

fn coeff_rel(got: &[f64], reference: &[f64]) -> f64 {
    let scale = reference.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    worst / scale
}

/// Coefficients of the same cosine orbit sampled half a period later.
fn half_period(coeff: &[f64], k_count: usize, d: usize) -> Vec<f64> {
    let mut out = coeff.to_vec();
    for k in (1..k_count).step_by(2) {
        for a in 0..d {
            out[k * d + a] = -out[k * d + a];
        }
    }
    out
}

fn cbe_library() -> PathBuf {
    spectral_instanton::locate_cbe_library().expect("libcbe")
}

/// The Hessian convention used by the Python CBE reference.
struct FiniteDifferenceCbe {
    inner: CbePes,
    step: f64,
}

impl FiniteDifferenceCbe {
    fn open(step: f64) -> Result<Self, SiError> {
        Ok(Self {
            inner: CbePes::open(&cbe_library())?,
            step,
        })
    }
}

impl Pes for FiniteDifferenceCbe {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.inner.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        if x.len() != v.len() || x.is_empty() || !(self.step.is_finite() && self.step > 0.0) {
            return Err(SiError::value(
                "finite-difference CBE product shape or step",
            ));
        }
        let d = x.len();
        let mut points = Vec::with_capacity(2 * d * d);
        for column in 0..d {
            let mut plus = x.to_vec();
            plus[column] += self.step;
            points.extend(plus);
        }
        for column in 0..d {
            let mut minus = x.to_vec();
            minus[column] -= self.step;
            points.extend(minus);
        }
        let gradient = self
            .inner
            .evaluate(&points, 2 * d, d, 1)
            .gradient
            .ok_or_else(|| SiError::runtime("CBE finite difference returned no gradient"))?;
        let derivative = |column: usize, row: usize| {
            (gradient[column * d + row] - gradient[(d + column) * d + row]) / (2.0 * self.step)
        };
        let mut product = vec![0.0; d];
        for row in 0..d {
            for column in 0..d {
                let symmetric = 0.5 * (derivative(column, row) + derivative(row, column));
                product[row] += symmetric * v[column];
            }
        }
        if product.iter().all(|value| value.is_finite()) {
            Ok(product)
        } else {
            Err(SiError::runtime("non-finite finite-difference CBE product"))
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let value = self.product(x, v)?;
        let mut jet = self.inner.directional(x, v)?;
        jet.value = value;
        Ok(jet)
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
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
    ) -> Result<spectral_instanton::RigidSymmetry, SiError> {
        self.inner.rigid_symmetry(x, masses)
    }
}

fn load_f64(path: &std::path::Path) -> Vec<f64> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    bytes
        .chunks(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn quadrature_is_exact_for_retained_products() -> Result<(), Box<dyn std::error::Error>> {
    let worst = quadrature_self_check(1.0, 16)?;
    assert!(worst < 1e-12, "{worst}");
    Ok(())
}

#[test]
fn double_well_pes_matches_analytic_samples() {
    let mut pes = DoubleWell::new(1.0);
    let xs = [0.0, 5.0, 2.5];
    let got = pes.evaluate(&xs, 3, 1, 2);
    let h = got.hessian.unwrap();
    assert!((got.energy[0] - 1.0).abs() < 1e-15);
    assert!((got.energy[1]).abs() < 1e-15);
    assert!((got.energy[2] - 0.5625).abs() < 1e-15);
    assert!((h[0] - (-0.16)).abs() < 1e-15);
    assert!((h[1] - 0.32).abs() < 1e-15);
    assert!((h[2] - (-0.04)).abs() < 1e-15);
}

#[test]
fn double_well_splitting_matches_python() {
    // Closed cotangent pair sum, Python hill.py on this tree.
    // The integral tail locked phi2 0.26041669386977417, 4.76e-10 relative away.
    let rows = [
        (1.0, 3.8614452168958465e-4),
        (2.0, 4.392352973546909e-8),
        (0.5, 3.0445190875567258e-2),
        (0.25, 2.2732416995271787e-1),
    ];
    for (v0, split_py) in rows {
        let got = spectral_splitting(v0).expect("splitting");
        let rp = rel(got.phi2, 0.2604166939937343);
        let rs = rel(got.splitting, split_py);
        eprintln!(
            "double-well V0 {v0} phi2 {rp:.3e} splitting {rs:.3e} modes {} nq {}",
            got.modes, got.nq
        );
        assert!(rp <= 1e-10, "V0 {v0} phi2 rel {rp} got {}", got.phi2);
        assert!(rs <= 1e-10, "V0 {v0} split rel {rs} got {}", got.splitting);
        assert_eq!(got.modes, 95);
        assert_eq!(got.nq, 512);
    }
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn cbe_kappa_matches_python() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut pes = CbePes::open(&cbe_library()).expect("libcbe");
    let x = load_f64(&root.join("testdata/cbe_saddle_x.f64"));
    assert_eq!(x.len(), 18);
    let spot = pes.evaluate(&x, 1, 18, 1);
    assert!((spot.energy[0] - 0.02390847656917816).abs() <= 1e-15);
    let mut along = vec![0.0; x.len()];
    along[0] = 1.0;
    let mut across = vec![0.0; x.len()];
    across[3] = 1.0;
    let column = pes.directional(&x, &along).expect("product");
    let other = pes.directional(&x, &across).expect("product");
    let i = along.iter().position(|c| *c != 0.0).expect("axis");
    let j = across.iter().position(|c| *c != 0.0).expect("axis");
    let left = other.value[i];
    let right = column.value[j];
    let bound = column.roundoff() + other.roundoff();
    assert!(
        (left - right).abs() <= bound,
        "curvature product is symmetric: {left} {right} bound {bound}"
    );
    let e_ts = 0.02390847656917816;
    let temp_2014 = pre_codata_kelvin(300.0);
    let got = spectral_kappa(&mut pes, &x, e_ts, temp_2014).expect("kappa");
    let py_coeff = load_f64(&root.join("testdata/cbe300_coeff.f64"));
    assert_eq!(got.instanton.k_count, 16);
    assert_eq!(got.instanton.coeff.len(), py_coeff.len());
    let d = 18usize;
    let k_count = got.instanton.k_count;
    let beta = 1.0 / (KB_DEFAULT * temp_2014);
    let masses = cbe_masses();
    // cos(2 pi k (tau + beta/2) / beta) = (-1)^k cos(2 pi k tau / beta).
    // Odd modes change sign. Even modes do not. That is one orbit.
    let aligned = half_period(&py_coeff, k_count, d);
    let raw = coeff_rel(&got.instanton.coeff, &py_coeff);
    let phased = coeff_rel(&got.instanton.coeff, &aligned);
    let mut spoiled = py_coeff.clone();
    for a in 0..d {
        spoiled[2 * d + a] = -spoiled[2 * d + a];
    }
    let not_phase = coeff_rel(&got.instanton.coeff, &half_period(&spoiled, k_count, d));
    eprintln!("cbe300 coeff raw {raw:.6e} half-period {phased:.6e} spoiled {not_phase:.6e}");
    // The sign of the imaginary mode fixes which of the two phases the solver
    // lands on; both are the same orbit.
    assert!(
        raw <= 1e-10 || phased <= 1e-10,
        "coeff |rel| raw {raw} half-period {phased}"
    );
    let aligned = if raw <= 1e-10 {
        py_coeff.clone()
    } else {
        aligned
    };
    assert!(
        not_phase > 1e-2,
        "a non-equivalent sign change still matched, rel {not_phase}"
    );
    let n_tau = 32usize;
    let tau: Vec<f64> = (0..n_tau).map(|i| beta * i as f64 / n_tau as f64).collect();
    let x_rust = cosine_path(&got.instanton.coeff, k_count, d, beta, &tau);
    let x_py = cosine_path(&aligned, k_count, d, beta, &tau);
    let path = x_rust
        .iter()
        .zip(&x_py)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let path_scale = x_py.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let g_rust = pes.evaluate(&x_rust, n_tau, d, 1).gradient.unwrap();
    let g_py = pes.evaluate(&x_py, n_tau, d, 1).gradient.unwrap();
    let grad = g_rust
        .iter()
        .zip(&g_py)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let grad_scale = g_py.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-30);
    let (_, b_py) = kinetic_integrals(&aligned, k_count, d, beta, &masses);
    let phase_py = 0.5 * (2.0 * std::f64::consts::PI * b_py).ln();
    eprintln!(
        "cbe300 path {path:.3e} grad {grad:.3e} phase rel {:.3e}",
        rel(got.phase, phase_py)
    );
    assert!(path / path_scale <= 1e-10, "path gap {path}");
    assert!(grad / grad_scale <= 1e-10, "gradient gap {grad}");
    assert!(
        rel(got.phase, phase_py) <= 1e-10,
        "prefactor phase {}",
        got.phase
    );
    let ra = rel(got.action, -0.13982931477564864);
    let reference: serde_json::Value = serde_json::from_reader(
        std::fs::File::open(root.join("testdata/cbe300_ref.json")).unwrap(),
    )
    .unwrap();
    let kappa_py = reference["kappa"].as_f64().unwrap();
    let rk = rel(got.kappa, kappa_py);
    drop(pes);
    let mut finite = FiniteDifferenceCbe::open(HESS_STEP).expect("finite-difference CBE");
    let finite_kappa =
        spectral_kappa(&mut finite, &x, e_ts, temp_2014).expect("finite-difference kappa");
    drop(finite);
    let mut wide = FiniteDifferenceCbe::open(HESS_STEP + HESS_STEP).expect("wide CBE difference");
    let wide_kappa =
        spectral_kappa(&mut wide, &x, e_ts, temp_2014).expect("wide finite-difference kappa");
    // A centred difference is a + b h² + O(h⁴), so the h-step truncation
    // estimate is one third of the difference between the h and 2h results.
    let finite_truncation = rel(finite_kappa.kappa, wide_kappa.kappa) / 3.0;
    let finite_python = rel(finite_kappa.kappa, kappa_py);
    let convention = rel(got.kappa, finite_kappa.kappa);
    let convention_bound = convention + finite_truncation;
    eprintln!(
        "cbe300 coeff {phased:.3e} action {ra:.3e} rust-kappa {} python-kappa {kappa_py} \
         kappa {rk:.3e} \
         finite-python {finite_python:.3e} finite-truncation {finite_truncation:.3e} \
         gradient-convention {convention:.3e} K {} modes {} nq {}",
        got.kappa, got.instanton.k_count, got.modes, got.nq
    );
    assert!(ra <= 1e-10, "action rel {ra} got {}", got.action);
    assert!(
        finite_python <= finite_truncation,
        "finite-difference kappa rel {finite_python} exceeds truncation {finite_truncation}: \
         got {} reference {kappa_py}",
        finite_kappa.kappa
    );
    assert!(
        rk <= convention_bound,
        "complex-step kappa rel {rk} exceeds gradient convention {convention} \
         plus finite-difference truncation {finite_truncation}: got {} reference {kappa_py}",
        got.kappa
    );
    assert_eq!(got.modes, 18);
    assert_eq!(got.nq, 128);
}
