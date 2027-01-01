// Decoupled spectator modes and the tunnelling factor. The orbit solve leaves
// translations in the residual: the transverse springs are not symmetries.
use spectral_instanton::DoubleWell;

/// The rate assembly of the host: ln kappa = h.raw + phase + sum ln 2sinh - action,
/// on any `Pes`, with the orbit solved from the saddle.
fn assemble_kappa<P: spectral_instanton::Pes>(
    pes: &mut P,
    x_ts: &[f64],
    h_ts: &[f64],
    mode: &[f64],
    masses: &[f64],
    e_ts: f64,
    beta: f64,
) -> (f64, f64, f64) {
    use spectral_instanton::{
        fluctuation_nq, fluctuation_samples, hill_log_ratio_tol, kinetic_integrals,
        solve_orbit_with, CallCounter, OrbitFrame, OrbitOptions, OrbitSeed,
    };
    let d = masses.len();
    let mut counter = CallCounter::default();
    let mut rayleigh = 0.0;
    for (i, left) in mode.iter().enumerate() {
        for (j, right) in mode.iter().enumerate() {
            rayleigh += left * h_ts[i * d + j] * right;
        }
    }
    let seed = OrbitSeed::Saddle {
        x_ts,
        rayleigh,
        mode,
    };
    let options = OrbitOptions {
        rigid_generators: false,
        ..OrbitOptions::default()
    };
    let inst = solve_orbit_with(
        &seed,
        &OrbitFrame {
            masses,
            motion: spectral_instanton::ExternalMotion::None,
        },
        e_ts,
        beta,
        pes,
        &mut counter,
        1e-10,
        &options,
    )
    .expect("orbit");
    let k = inst.k_count;
    let (kinetic, b_int) = kinetic_integrals(&inst.coeff, k, d, beta, masses);
    let nq = fluctuation_nq(k).max(64);
    let (w, x) =
        fluctuation_samples(&inst.coeff, k, beta, masses, pes, &mut counter, nq).expect("products");
    let energies = pes.evaluate(&x, nq, d, 0);
    let sum: f64 = energies.energy.iter().map(|e| e - e_ts).sum();
    let action = sum * (beta / nq as f64) + kinetic;
    let h = hill_log_ratio_tol(&w, nq, d, beta, 1, Some(nq / 4 - 1), true, 1e-7).expect("hill");
    let phase = spectral_instanton::thermal_phase(b_int).expect("phase");
    // Stable saddle modes: mass-weighted eigenvalues of the diagonal h_ts here.
    let mut log_2sinh = 0.0;
    for a in 1..d {
        let lam = h_ts[a * d + a] / masses[a];
        log_2sinh += (2.0 * (0.5 * beta * lam.sqrt()).sinh()).ln();
    }
    (h.raw + phase + log_2sinh - action, h.raw, action)
}

#[test]
fn decoupled_spectator_modes_leave_kappa_unchanged() {
    // V0 = 1, x0 = 5: the barrier frequency is 0.4 (mass 1), the crossover
    // beta is 2 pi / 0.4 = 15.7; beta = 40 keeps the solver's halved start
    // (beta 20) below crossover as well. Two transverse
    // springs of frequency 0.3 are decoupled from the transfer, so the
    // tunnelling factor must not see them: their 2 sinh factors in h.raw cancel
    // against the explicit saddle sum.
    // The transverse springs anchor the particle: its translations are not
    // symmetries of the action and must not be bordered out.
    let beta = 40.0;
    let mut line = DoubleWell::new(1.0);
    eprintln!("spectator test: line");
    let (ln_k1, raw1, action1) =
        assemble_kappa(&mut line, &[0.0], &[-0.16], &[1.0], &[1.0], 1.0, beta);
    let k_t = 0.09;
    let mut cell = DoubleWell::new(1.0);
    cell.k_trans = k_t;
    let h3 = [-0.16, 0.0, 0.0, 0.0, k_t, 0.0, 0.0, 0.0, k_t];
    eprintln!("spectator test: cell");
    let (ln_k3, raw3, action3) = assemble_kappa(
        &mut cell,
        &[0.0; 3],
        &h3,
        &[1.0, 0.0, 0.0],
        &[1.0; 3],
        1.0,
        beta,
    );
    let two_sinh = 2.0 * (2.0 * (0.5 * beta * k_t.sqrt()).sinh()).ln();
    eprintln!("spectator test: ln kappa line {ln_k1:.9} cell {ln_k3:.9}; raw {raw1:.9} {raw3:.9}; action {action1:.9} {action3:.9}; 2 sinh {two_sinh:.9}");
    assert!(
        (action1 - action3).abs() < 1e-8,
        "action {action1} vs {action3}"
    );
    assert!(
        (raw3 - raw1 + two_sinh).abs() < 1e-6,
        "h.raw convention: {raw3} - {raw1} should be {}",
        -two_sinh
    );
    assert!((ln_k1 - ln_k3).abs() < 1e-6, "ln kappa {ln_k1} vs {ln_k3}");
    assert!(
        ln_k1 > 0.0,
        "tunnelling factor below crossover must exceed one: {ln_k1}"
    );
}
