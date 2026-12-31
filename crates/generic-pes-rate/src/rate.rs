//! Finite-bead imaginary-free-energy rate for a generic potential.
//!
//! The fluctuation product is the ring-polymer determinant at the same bead
//! count and the same `β` on the instanton and, for a bound reactant, on the
//! harmonic ring polymer at the reactant minimum. The cosine spectral Hill
//! determinant is not used here.

use crate::block_score::local_basis;
use crate::free_turn::{free_motion, Station};
use crate::instanton::require_morse_index;
use crate::logdet::elimination_rounding;
use crate::pes::{Pes, PesOut};
use crate::ring::{fluctuation, global_translations, time_shift_vector, Ring};
use crate::GenericPesError;

// DALTON_IN_ELECTRON_MASSES and ATOMIC_UNIT_OF_TIME_S are not exported by rgpot.
pub const AU_TIME_S: f64 = 2.4188843265857e-17;
/// Boltzmann constant in Hartree per kelvin, `3.1668115634556e-6` (CODATA
/// 2018), pinned as a bit pattern.
///
/// It is `rgpot::units::KB_HARTREE` in `CppCore/rgpot/units.hpp` of `rgpot`
/// 3.8.0, the release the sibling `spectral-instanton` crate builds on. It is
/// checked in so that a build needs neither a C++ compiler nor an `rgpot`
/// checkout.
pub const KB_HARTREE: f64 = f64::from_bits(0x3eca90ad11890cbc);
pub const AMU_AU: f64 = 1822.8885;
const CM_PER_HARTREE: f64 = 219_474.631_363;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Jacobian {
    /// `sqrt(2 π S0 / ℏ)`. Matches the bead phase `0.5 ln(2 π S0)` at `ℏ = 1`.
    SqrtTwoPiS0,
    /// `sqrt(S0 / (2 π ℏ))`. Coleman's factor. It is not the bead-phase factor.
    SqrtS0OverTwoPi,
    /// Replaces `S0` by the total action. This is the wrong substitution.
    TotalAction,
}

#[derive(Clone, Debug)]
pub struct RateReport {
    pub beads: usize,
    pub beta: f64,
    pub action: f64,
    pub s0: f64,
    /// Dimensionless transmission ratio. This is not a rate.
    pub log_kappa: f64,
    /// `ln(k Q_r)` from Richardson and Althorpe, J. Chem. Phys. 131, 214106 (2009).
    /// Atomic units, `hbar = 1`.
    pub log_k_qr: f64,
    /// `ln k` after dividing by the reactant partition. Set only by `rate_from_well`.
    pub log_k_au: Option<f64>,
    pub k_au: Option<f64>,
    /// `k` in s^-1. Set only together with `log_k_au`.
    pub log_k_per_s: Option<f64>,
    pub k_per_s: Option<f64>,
    pub stationarity: f64,
    pub n_negative_kept: usize,
    pub n_removed: usize,
    pub gap_ratio: f64,
    pub time_overlap: f64,
    /// `‖(M−ρI)v‖` of the time quasimode.
    pub time_residual: f64,
    /// Residual-derived `|λ−ρ|` bound under the inertia gap.
    pub eigen_error_bound: f64,
    /// Certified `|log det' − log det'(M+τI)|` bound, at most `1e-4`.
    pub shift_error_bound: f64,
    /// Lower bound on the kept spectral gap, from inertia at `±σ`.
    pub certified_gap: f64,
    pub tau: f64,
    pub jacobian: Jacobian,
    pub turning: Option<f64>,
}

pub fn masses_from_dalton(amu_per_atom: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(amu_per_atom.len() * 3);
    for &m in amu_per_atom {
        let au = m * AMU_AU;
        out.push(au);
        out.push(au);
        out.push(au);
    }
    out
}

pub fn beta_from_kelvin(temperature_k: f64) -> f64 {
    1.0 / (KB_HARTREE * temperature_k)
}

pub fn crossover_temperature(omega_imag: f64) -> f64 {
    omega_imag.abs() / (2.0 * std::f64::consts::PI * KB_HARTREE)
}

fn jacobian_log(kind: Jacobian, s0: f64, action: f64) -> f64 {
    match kind {
        Jacobian::SqrtTwoPiS0 => 0.5 * (2.0 * std::f64::consts::PI * s0).ln(),
        Jacobian::SqrtS0OverTwoPi => 0.5 * (s0 / (2.0 * std::f64::consts::PI)).ln(),
        Jacobian::TotalAction => 0.5 * (2.0 * std::f64::consts::PI * action.abs()).ln(),
    }
}

/// Bead weight used by the v1 barrier ratio.
///
/// `n_removed ln P - (Pn - n_removed) ln β_N - 1/2 ln det'`.
/// Paired with `1/2 ln(2 π S0)` this is larger than `ln(k Q_r)` by `ln(2 π β)`.
fn bead_raw(log_abs_kept: f64, n_removed: usize, beads: usize, dof: usize, beta: f64) -> f64 {
    let beta_n = beta / beads as f64;
    let n_tot = beads * dof;
    n_removed as f64 * (beads as f64).ln()
        - (n_tot - n_removed) as f64 * beta_n.ln()
        - 0.5 * log_abs_kept
}

/// `ln(k Q_r)` without the Boltzmann factor.
///
/// Richardson and Althorpe, J. Chem. Phys. 131, 214106 (2009):
/// `k Q_r = (1/β_N) sqrt(S0 / 2π) Π' (β_N |η|)^{-1} exp(-S)` at `hbar = 1`.
/// `Π'` omits the time-shift mode. `|η| = sqrt(|λ|)` of the dynamical matrix.
fn richardson_prefactor(log_abs_kept: f64, n_kept: usize, beta_n: f64, s0: f64) -> f64 {
    -beta_n.ln() + 0.5 * (s0 / (2.0 * std::f64::consts::PI)).ln()
        - (n_kept as f64) * beta_n.ln()
        - 0.5 * log_abs_kept
}

/// Barrier-relative finite-bead factor, the bead analogue of a transmission ratio.
///
/// `v_barrier` is subtracted inside the action. There is no reactant well.
pub fn barrier_factor<P: Pes>(
    ring: &Ring,
    pes: &mut P,
    v_barrier: f64,
    jacobian: Jacobian,
) -> Result<RateReport, GenericPesError> {
    let gmax = crate::ring::max_abs(&ring.gradient(pes));
    if gmax > 1e-6 {
        return Err(GenericPesError::NotStationary { grad_norm: gmax });
    }
    let action = ring.action(pes, v_barrier);
    let s0 = ring.kinetic_s0();
    let (diag, spring) = ring.dynamical_matrix(pes);
    let time = time_shift_vector(ring);
    let fluct = fluctuation(&diag, ring.dof, spring, &[], Some(&time))?;
    require_morse_index(1, fluct.n_negative_kept)?;
    let n_tot = ring.beads * ring.dof;
    let n_kept = n_tot - fluct.n_removed;
    let log_kappa = bead_raw(
        fluct.log_abs_kept,
        fluct.n_removed,
        ring.beads,
        ring.dof,
        ring.beta,
    ) + jacobian_log(Jacobian::SqrtTwoPiS0, s0, action)
        - action;
    // `action` subtracts `v_barrier`, so the asymptote zero sits `v_barrier` lower.
    let log_k_qr = richardson_prefactor(fluct.log_abs_kept, n_kept, ring.beta_n(), s0)
        - action
        - ring.beta * v_barrier;
    let _ = jacobian;
    Ok(finish_kappa(
        ring, action, s0, log_kappa, log_k_qr, gmax, &fluct, None,
    ))
}

/// Unimolecular rate from a harmonic ring polymer at `reactant`.
///
/// The reactant uses the same bead count and the same `β`. Global translations
/// are removed on both sides. Rotations are not removed. The instanton also
/// removes the time-shift zero mode.
pub fn rate_from_well<P: Pes>(
    instanton: &Ring,
    reactant: &Ring,
    pes: &mut P,
    translations_instanton: &[Vec<f64>],
    translations_reactant: &[Vec<f64>],
    jacobian: Jacobian,
    turning: Option<f64>,
) -> Result<RateReport, GenericPesError> {
    if instanton.beads != reactant.beads || (instanton.beta - reactant.beta).abs() > 1e-12 {
        return Err(GenericPesError::InvalidInput(
            "reactant and instanton must share P and beta".into(),
        ));
    }
    let gmax = crate::ring::max_abs(&instanton.projected_gradient(pes, translations_instanton));
    if gmax > 1e-6 {
        return Err(GenericPesError::NotStationary { grad_norm: gmax });
    }
    let action_i = instanton.action(pes, 0.0);
    let action_r = reactant.action(pes, 0.0);
    let s0 = instanton.kinetic_s0();
    let (diag_i, spring_i) = instanton.dynamical_matrix(pes);
    let time = time_shift_vector(instanton);
    let fluct_i = fluctuation(
        &diag_i,
        instanton.dof,
        spring_i,
        translations_instanton,
        Some(&time),
    )?;
    require_morse_index(1, fluct_i.n_negative_kept)?;
    let at_reactant = pes.evaluate(&reactant.x, reactant.beads, reactant.dof, 2);
    let (diag_r, spring_r) = reactant.dynamical_blocks(&at_reactant.hessian);
    refuse_free_motion(
        reactant,
        &at_reactant,
        translations_reactant,
        2.0 * elimination_rounding(&diag_r, reactant.dof, spring_r),
    )?;
    let fluct_r = fluctuation(&diag_r, reactant.dof, spring_r, translations_reactant, None)
        .map_err(|error| match error {
            GenericPesError::RegularizedPivot(why) => {
                GenericPesError::RegularizedPivot(format!("the reactant: {why}"))
            }
            other => other,
        })?;
    require_morse_index(0, fluct_r.n_negative_kept)?;
    let n_tot = instanton.beads * instanton.dof;
    let kept_i = n_tot - fluct_i.n_removed;
    let kept_r = n_tot - fluct_r.n_removed;
    let beta_n = instanton.beta_n();
    let log_k_qr = richardson_prefactor(fluct_i.log_abs_kept, kept_i, beta_n, s0) - action_i;
    // The reactant has no time-shift factor. Its Gaussian product is Q_r.
    let log_q_r = -(kept_r as f64) * beta_n.ln() - 0.5 * fluct_r.log_abs_kept - action_r;
    let log_k_au = log_k_qr - log_q_r;
    let log_kappa = bead_raw(
        fluct_i.log_abs_kept,
        fluct_i.n_removed,
        instanton.beads,
        instanton.dof,
        instanton.beta,
    ) + jacobian_log(Jacobian::SqrtTwoPiS0, s0, action_i)
        - action_i
        - (bead_raw(
            fluct_r.log_abs_kept,
            fluct_r.n_removed,
            reactant.beads,
            reactant.dof,
            reactant.beta,
        ) - action_r);
    let _ = jacobian;
    Ok(finish_rate(
        instanton,
        action_i - action_r,
        s0,
        log_kappa,
        log_k_qr,
        log_k_au,
        gmax,
        &fluct_i,
        turning,
    ))
}

fn finish_kappa(
    ring: &Ring,
    action: f64,
    s0: f64,
    log_kappa: f64,
    log_k_qr: f64,
    stationarity: f64,
    fluct: &crate::ring::Fluctuation,
    turning: Option<f64>,
) -> RateReport {
    RateReport {
        beads: ring.beads,
        beta: ring.beta,
        action,
        s0,
        log_kappa,
        log_k_qr,
        log_k_au: None,
        k_au: None,
        log_k_per_s: None,
        k_per_s: None,
        stationarity,
        n_negative_kept: fluct.n_negative_kept,
        n_removed: fluct.n_removed,
        gap_ratio: fluct.gap_ratio,
        time_overlap: fluct.time_overlap,
        time_residual: fluct.time_residual,
        eigen_error_bound: fluct.eigen_error_bound,
        shift_error_bound: fluct.shift_error_bound,
        certified_gap: fluct.certified_gap,
        tau: fluct.tau,
        jacobian: Jacobian::SqrtS0OverTwoPi,
        turning,
    }
}

fn finish_rate(
    ring: &Ring,
    action: f64,
    s0: f64,
    log_kappa: f64,
    log_k_qr: f64,
    log_k_au: f64,
    stationarity: f64,
    fluct: &crate::ring::Fluctuation,
    turning: Option<f64>,
) -> RateReport {
    let log_k_per_s = log_k_au - AU_TIME_S.ln();
    RateReport {
        beads: ring.beads,
        beta: ring.beta,
        action,
        s0,
        log_kappa,
        log_k_qr,
        log_k_au: Some(log_k_au),
        k_au: Some(log_k_au.exp()),
        log_k_per_s: Some(log_k_per_s),
        k_per_s: Some(log_k_per_s.exp()),
        stationarity,
        n_negative_kept: fluct.n_negative_kept,
        n_removed: fluct.n_removed,
        gap_ratio: fluct.gap_ratio,
        time_overlap: fluct.time_overlap,
        time_residual: fluct.time_residual,
        eigen_error_bound: fluct.eigen_error_bound,
        shift_error_bound: fluct.shift_error_bound,
        certified_gap: fluct.certified_gap,
        tau: fluct.tau,
        jacobian: Jacobian::SqrtS0OverTwoPi,
        turning,
    }
}

/// Refuses a reactant with a group of atoms that moves freely as one piece.
/// `window` is the curvature that its ring takes for zero.
///
/// A reactant whose beads are not all in one place is left to the ring alone.
fn refuse_free_motion(
    reactant: &Ring,
    out: &PesOut,
    translations: &[Vec<f64>],
    window: f64,
) -> Result<(), GenericPesError> {
    let n = reactant.dof;
    let x = &reactant.x[..n];
    if reactant.x.chunks_exact(n).any(|bead| bead != x) || out.gradient.len() < n {
        return Ok(());
    }
    let removed = local_basis(translations, n)?;
    let station = Station {
        x,
        masses: &reactant.masses,
        gradient: &out.gradient[..n],
        hessian: &out.hessian[..n * n],
        removed: &removed,
    };
    let Some(motion) = free_motion(&station, window)? else {
        return Ok(());
    };
    let names: Vec<String> = motion.atoms.iter().map(|a| (a + 1).to_string()).collect();
    let names = match names.len() {
        0..=8 => names.join(", "),
        many => format!("{}, … ({many} atoms)", names[..6].join(", ")),
    };
    let limit = motion.resolution.sqrt() * CM_PER_HARTREE;
    let why = if motion.noisy {
        format!("the Hessian is too noisy to tell a vibration below {limit:.1} cm-1 from none")
    } else {
        format!(
            "its vibration would be below {limit:.1e} cm-1, which the ring cannot tell from none"
        )
    };
    let (what, advice) = if motion.shift {
        (
            "move",
            "If the whole system moves, pass its translations to the call (`global_translations`).",
        )
    } else {
        ("turn", "A ring cannot take out a rotation, so leave the rotation out of the coordinates and multiply the rate by its partition function, or use the `spectral-instanton` command for a free molecule.")
    };
    let held = if motion.noisy {
        "use exact second derivatives, or tighter gradients with a step that suits them: a longer one where their error dominates, a shorter one where it does not"
    } else {
        "find the minimum more exactly"
    };
    Err(GenericPesError::RegularizedPivot(format!(
        "the reactant: atoms {names} {what} freely as one piece: once the force left at this geometry is taken off, {why}. The rate would depend on how exactly the minimum was found. {advice} If a weak force does hold the atoms, {held}. See \"Directions without a restoring force\" in API.md of generic-pes-rate"
    )))
}

pub fn collapsed_reactant(template: &Ring, x_min: &[f64]) -> Ring {
    let mut x = vec![0.0; template.beads * template.dof];
    for bead in 0..template.beads {
        for a in 0..template.dof {
            x[template.index(bead, a)] = x_min[a];
        }
    }
    Ring {
        beads: template.beads,
        dof: template.dof,
        beta: template.beta,
        masses: template.masses.clone(),
        x,
    }
}

pub fn translations_or_empty(
    ring: &Ring,
    periodic: bool,
) -> Result<Vec<Vec<f64>>, GenericPesError> {
    if periodic {
        global_translations(ring, crate::ring::RigidFrame::Periodic)
    } else {
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod pinned_constant_tests {
    use super::KB_HARTREE;

    #[test]
    fn kb_hartree_is_the_rgpot_header_literal() {
        assert_eq!(KB_HARTREE.to_bits(), 3.1668115634556e-6_f64.to_bits());
    }
}
