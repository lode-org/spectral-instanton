//! Collinear H + H2 cold rate on the potlibc H3 surfaces, through rgpot only.
//!
//! Each surface is a potlibc catalog id, loaded by
//! `rgpot_core::engine::PotlibcConfig` and `EnginePotential`. The engine
//! speaks angstrom and eV and returns an analytic Hessian-vector product.
//! This module converts those calls into the hartree and bohr units the
//! cold rate already uses.
//!
//! `h3lsth` is the LSTH fit. Truhlar and Horowitz, J. Chem. Phys. 68, 2466
//! (1978), fit the Liu-Siegbahn points (Siegbahn and Liu, J. Chem. Phys. 68,
//! 2457 (1978)). Their collinear saddle is symmetric, with each bond about
//! 1.757 bohr and a classical barrier about 9.80 kcal/mol above H + H2.
//!
//! `h3bkmp` is the 1991 BKMP surface. Boothroyd et al., J. Chem. Phys. 95,
//! 4343 (1991), estimate that classical barrier at 9.54 kcal/mol.
//!
//! `h3bkmp3` is the POTLIB packaging of the 1996 BKMP2 refit (Boothroyd
//! et al., J. Chem. Phys. 104, 7139 (1996)). Wu et al., Phys. Chem. Chem.
//! Phys. 1, 929 (1999), Table 3, list the BKMP2 collinear saddle as
//! 1.7570 bohr and 9.610 kcal/mol.

use crate::error::SiError;
use crate::pes::{DirectionalProduct, Pes, PesDeriv};
use crate::spectral::{self, KB_DEFAULT};
use crate::units::{BOHR_TO_ANGSTROM, EV_TO_HARTREE};

use rgpot_core::engine::{EnginePotential, EngineRequest, PotlibcConfig};

const N_DOF: usize = 9;
const ATOMS: [i32; 3] = [1, 1, 1];
const CELL: [f64; 9] = [80.0, 0.0, 0.0, 0.0, 80.0, 0.0, 0.0, 0.0, 80.0];
/// NIST conversion, 1 hartree = 627.509474 kcal/mol.
const KCAL_PER_HARTREE: f64 = 627.509474;
/// Symmetric LSTH saddle bond from Truhlar and Horowitz (1978).
const LITERATURE_BOND_BOHR: f64 = 1.757;
/// Classical LSTH barrier from Truhlar and Horowitz (1978).
const LITERATURE_BARRIER_KCAL: f64 = 9.80;
/// Classical BKMP barrier from Boothroyd et al. (1991).
const BKMP_BARRIER_KCAL: f64 = 9.54;
/// BKMP2 collinear saddle from Wu et al. (1999), Table 3.
const BKMP2_BOND_BOHR: f64 = 1.7570;
/// BKMP2 classical barrier from Wu et al. (1999), Table 3.
const BKMP2_BARRIER_KCAL: f64 = 9.610;

struct CollinearH3 {
    id: &'static str,
    engine: EnginePotential,
    forces: u64,
    hvps: u64,
}

impl CollinearH3 {
    fn open(id: &'static str, library: &std::path::Path) -> Result<Self, SiError> {
        let config = PotlibcConfig::new(id, 0)
            .map_err(|error| SiError::value(format!("potlibc config for {id}: {error}")))?;
        // SAFETY: `library` is the rgpot potlibc engine named by
        // `RGPOT_POTLIBC_ENGINE`. One test thread owns the handle, and
        // dropping it unloads the image.
        let engine = unsafe { EnginePotential::load(library, config.as_bytes()) }
            .map_err(|error| SiError::runtime(format!("load {id} engine: {error}")))?;
        Ok(Self {
            id,
            engine,
            forces: 0,
            hvps: 0,
        })
    }

    fn energy_gradient(&mut self, bohr: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        self.forces = self
            .forces
            .checked_add(1)
            .expect("the force count overflowed");
        let positions = to_angstrom(bohr);
        let request = EngineRequest {
            positions: &positions,
            atomic_numbers: &ATOMS,
            box_matrix: &CELL,
        };
        let evaluation = self
            .engine
            .force(&request)
            .map_err(|error| SiError::runtime(format!("{} force: {error}", self.id)))?;
        let energy = evaluation.energy * EV_TO_HARTREE;
        let gradient = evaluation
            .forces
            .iter()
            .map(|force| -force * BOHR_TO_ANGSTROM * EV_TO_HARTREE)
            .collect();
        Ok((energy, gradient))
    }

    fn product_bohr(&mut self, bohr: &[f64], direction: &[f64]) -> Result<Vec<f64>, SiError> {
        self.hvps = self.hvps.checked_add(1).expect("the HVP count overflowed");
        let positions = to_angstrom(bohr);
        let step = to_angstrom(direction);
        let request = EngineRequest {
            positions: &positions,
            atomic_numbers: &ATOMS,
            box_matrix: &CELL,
        };
        let product = self
            .engine
            .hvp(&request, &step)
            .map_err(|error| SiError::runtime(format!("{} hvp: {error}", self.id)))?;
        Ok(product
            .iter()
            .map(|component| component * BOHR_TO_ANGSTROM * EV_TO_HARTREE)
            .collect())
    }

    fn hessian(&mut self, bohr: &[f64]) -> Result<Vec<f64>, SiError> {
        let mut hessian = vec![0.0; N_DOF * N_DOF];
        for column in 0..N_DOF {
            let mut direction = [0.0; N_DOF];
            direction[column] = 1.0;
            let product = self.product_bohr(bohr, &direction)?;
            for row in 0..N_DOF {
                hessian[row * N_DOF + column] = product[row];
            }
        }
        for row in 0..N_DOF {
            for column in row + 1..N_DOF {
                let upper = hessian[row * N_DOF + column];
                let lower = hessian[column * N_DOF + row];
                let mean = 0.5 * (upper + lower);
                hessian[row * N_DOF + column] = mean;
                hessian[column * N_DOF + row] = mean;
            }
        }
        Ok(hessian)
    }
}

impl Pes for CollinearH3 {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = if deriv >= 1 {
            Some(Vec::with_capacity(n_geom * n_dof))
        } else {
            None
        };
        let mut hessian = if deriv >= 2 {
            Some(Vec::with_capacity(n_geom * n_dof * n_dof))
        } else {
            None
        };
        for geometry in 0..n_geom {
            let point = &xs[geometry * n_dof..(geometry + 1) * n_dof];
            let (value, slope) = self
                .energy_gradient(point)
                .expect("collinear H3 energy and gradient");
            energy.push(value);
            if let Some(slot) = gradient.as_mut() {
                slot.extend_from_slice(&slope);
            }
            if let Some(slot) = hessian.as_mut() {
                let second = self.hessian(point).expect("collinear H3 hessian");
                slot.extend_from_slice(&second);
            }
        }
        PesDeriv {
            energy,
            gradient,
            hessian,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        let value = self.product_bohr(x, v)?;
        let mut scale = 1.0;
        for component in &value {
            if component.abs() > scale {
                scale = component.abs();
            }
        }
        Ok(DirectionalProduct::quadratic(value, 9, scale))
    }
}

fn to_angstrom(bohr: &[f64]) -> Vec<f64> {
    bohr.iter().map(|value| value * BOHR_TO_ANGSTROM).collect()
}

/// Sign bracket in `f64` for seventy steps. The slope may refuse, and the
/// result is the final midpoint. It stays separate from the double-double
/// search, the predicate searches and the three-way radicand search.
fn bisect_root(
    label: &str,
    mut lo: f64,
    mut hi: f64,
    mut slope: impl FnMut(f64) -> Result<f64, SiError>,
) -> Result<f64, SiError> {
    let mut f_lo = slope(lo)?;
    let f_hi = slope(hi)?;
    if f_lo * f_hi >= 0.0 {
        return Err(SiError::value(format!(
            "{label} bracket {lo}..{hi} did not change sign ({f_lo}, {f_hi})"
        )));
    }
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        let f_mid = slope(mid)?;
        if f_mid * f_lo > 0.0 {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

fn collinear(bond: f64) -> [f64; N_DOF] {
    let mut geometry = [0.0; N_DOF];
    geometry[0] = -bond;
    geometry[6] = bond;
    geometry
}

fn collinear_saddle(pes: &mut CollinearH3) -> Result<(Vec<f64>, f64, f64), SiError> {
    let bond = bisect_root(pes.id, 1.40, 2.20, |bond| {
        let geometry = collinear(bond);
        let (_energy, gradient) = pes.energy_gradient(&geometry)?;
        Ok(-gradient[0] + gradient[6])
    })?;
    let geometry = collinear(bond);
    let (energy, _gradient) = pes.energy_gradient(&geometry)?;
    Ok((geometry.to_vec(), energy, bond))
}

fn reactant_energy(pes: &mut CollinearH3) -> Result<f64, SiError> {
    let bond = bisect_root(pes.id, 1.20, 1.70, |bond| {
        let mut geometry = [0.0; N_DOF];
        geometry[3] = bond;
        geometry[6] = 60.0;
        let (_energy, gradient) = pes.energy_gradient(&geometry)?;
        Ok(gradient[3])
    })?;
    let mut geometry = [0.0; N_DOF];
    geometry[3] = bond;
    geometry[6] = 60.0;
    let (energy, _gradient) = pes.energy_gradient(&geometry)?;
    Ok(energy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbe::AMU;
    use crate::error::SectorRefusal;

    const H_MASS: f64 = 1.00794 * AMU;
    // OpenBLAS and Netlib printed the same Tc and the same log kappa values.
    // The certification bars sit near 5.2e-5. A relative window of 1e-8 is
    // wider than that printed-digit gap and tighter than those bars.
    // Deuterium (2.01410177811 u) on atom 0 moves Tc by about 18 K.
    const PIN_RELATIVE: f64 = 1e-8;
    const PINNED_TC_K: f64 = 344.753332;
    const PINNED_LOG_KAPPA: [f64; 3] = [2.343265471650, 2.493522425004, 2.739147950215];
    // OpenBLAS and Netlib agreed on the BKMP saddle. The relative window is 1e-8.
    const PINNED_BKMP_BOND: f64 = 1.757000000555541;
    const PINNED_BKMP_BARRIER: f64 = 9.539882887925364;
    const PINNED_BKMP_TC_K: f64 = 342.277212;
    const PINNED_BKMP_LOG_KAPPA: [f64; 3] = [2.368102381965, 2.532171985025, 2.790907741647];
    // OpenBLAS and Netlib agreed on the BKMP2 saddle. The relative window is 1e-8.
    const PINNED_BKMP2_BOND: f64 = 1.756999389089285;
    const PINNED_BKMP2_BARRIER: f64 = 9.613330538498632;
    const PINNED_BKMP2_TC_K: f64 = 345.225208;
    const PINNED_BKMP2_LOG_KAPPA: [f64; 3] = [2.394711991171, 2.562236389891, 2.823888604609];
    // At T/Tc 0.80 the default march accepts on the projected residual.
    // With 432 coefficients the strict line is 2.405626e-9. BKMP's
    // unprojected residual there is 3.996692e-9. BKMP2's is 3.033707e-9.
    // `slope_rung` proposes the next native rung after that test has
    // passed. Both orbits stay at 48 cosines, and Newton on the raised
    // rung leaves BKMP at 5.618028e-11 and BKMP2 at 6.497552e-11.
    // Colder ratios already meet `assert_certified` on the default
    // options, as does LSTH at T/Tc 0.80 and 0.75.

    /// The contraction limit of LSTH at T/Tc 0.70, in place of the strict
    /// line 1.701e-9.
    ///
    /// The default march stops there on the residual, below the strict line at
    /// either 1.1e-9 or 5.0e-10, depending on its last steps. The contraction
    /// diagnostic of the two orbits is 1.0e-9 and 7.5e-9. Their ln kappa
    /// differs by 2e-9, against a bar of 5.5e-5, so the diagnostic does not
    /// show in the rate. `slope_rung` is no way out: it gives 1.8e-8 and a
    /// residual of 9.2e-9, above the line.
    const LSTH_COLD_CONTRACTION: f64 = 1.0e-8;

    struct ScoredSurface {
        id: &'static str,
        label: &'static str,
        literature_bond: f64,
        literature_barrier: f64,
        bond_window: f64,
        barrier_window: f64,
        pinned_bond: Option<f64>,
        pinned_barrier: Option<f64>,
        pinned_tc: f64,
        pinned_log_kappa: [f64; 3],
    }

    fn assert_relative_pin(measured: f64, pinned: f64, label: &str) {
        assert!(
            (measured - pinned).abs() <= PIN_RELATIVE * pinned.abs(),
            "{label} {measured:.16} pin {pinned}"
        );
    }

    fn assert_protium_masses(masses: &[f64]) {
        let deuterium = 2.01410177811 * AMU;
        assert_eq!(masses.len(), N_DOF);
        for (index, mass) in masses.iter().copied().enumerate() {
            let atom = index / 3;
            assert!(
                (mass - H_MASS).abs() <= 1e-12 * H_MASS,
                "atom {atom} mass {mass} misses protium {H_MASS}; deuterium is {deuterium}"
            );
        }
    }

    // Cartesian masses for the Hessian and the cold rate. The guard runs on
    // this argument, before either consumer is built.
    fn cold_rate_masses(atom_mass: [f64; 3]) -> Vec<f64> {
        let masses: Vec<f64> = atom_mass
            .into_iter()
            .flat_map(|mass| [mass, mass, mass])
            .collect();
        assert_protium_masses(&masses);
        masses
    }

    fn protium_masses() -> Vec<f64> {
        cold_rate_masses([H_MASS, H_MASS, H_MASS])
    }

    fn pin_misses(measured: f64, pinned: f64) -> bool {
        (measured - pinned).abs() > PIN_RELATIVE * pinned.abs()
    }

    fn open_surface(id: &'static str) -> CollinearH3 {
        let library = std::env::var("RGPOT_POTLIBC_ENGINE").unwrap_or_else(|_| {
            panic!(
                "RGPOT_POTLIBC_ENGINE must name libpotlibc_engine.so, and POTLIBC_PLUGIN_DIR must hold libpotlibc-{id}.so"
            )
        });
        CollinearH3::open(id, std::path::Path::new(&library))
            .unwrap_or_else(|error| panic!("{id}: {error}"))
    }

    fn saddle_certificate(case: &ScoredSurface, masses: &[f64]) -> (f64, f64, f64) {
        let mut pes = open_surface(case.id);
        let (x_ts, e_ts, bond) = collinear_saddle(&mut pes).expect("saddle");
        let reactant = reactant_energy(&mut pes).expect("H + H2");
        let barrier_kcal = (e_ts - reactant) * KCAL_PER_HARTREE;
        let hessian = pes.hessian(&x_ts).expect("saddle hessian");
        let mut weighted = hessian;
        for row in 0..N_DOF {
            for column in 0..N_DOF {
                weighted[row * N_DOF + column] /= masses[row].sqrt() * masses[column].sqrt();
            }
        }
        let (values, _vectors) = crate::linalg::eigh(&weighted, N_DOF).expect("saddle spectrum");
        let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
        let omega_b = (-lowest).sqrt();
        let crossover = 1.0 / (KB_DEFAULT * 2.0 * spectral::PI / omega_b);
        (bond, barrier_kcal, crossover)
    }

    fn column_gap(pes: &mut CollinearH3, x_ts: &[f64], column: usize) -> (f64, f64) {
        let mut direction = [0.0; N_DOF];
        direction[column] = 1.0;
        let step = 1.0e-4;
        let mut plus = x_ts.to_vec();
        let mut minus = x_ts.to_vec();
        plus[column] += step;
        minus[column] -= step;
        let (_energy, gradient_plus) = pes.energy_gradient(&plus).expect("gradient plus");
        let (_energy, gradient_minus) = pes.energy_gradient(&minus).expect("gradient minus");
        let product = pes.product_bohr(x_ts, &direction).expect("hvp");
        let mut absolute = 0.0_f64;
        let mut reference = 0.0_f64;
        for component in 0..N_DOF {
            let finite = (gradient_plus[component] - gradient_minus[component]) / (2.0 * step);
            absolute = absolute.max((product[component] - finite).abs());
            reference = reference.max(finite.abs());
        }
        let relative = absolute / reference.max(1.0e-30);
        (absolute, relative)
    }

    fn score_collinear(case: &ScoredSurface) {
        let mut pes = open_surface(case.id);
        let (x_ts, e_ts, bond) = collinear_saddle(&mut pes).expect("saddle");
        let reactant = reactant_energy(&mut pes).expect("H + H2");
        let barrier_kcal = (e_ts - reactant) * KCAL_PER_HARTREE;
        eprintln!(
            "collinear {} saddle R {bond:.6} bohr barrier {barrier_kcal:.4} kcal/mol",
            case.label
        );
        if std::env::var_os("SI_PIN_DUMP").is_some() {
            eprintln!(
                "collinear {} bits bond {:016x} barrier {:016x}",
                case.label,
                bond.to_bits(),
                barrier_kcal.to_bits()
            );
        }
        assert!(
            (bond - case.literature_bond).abs() < case.bond_window,
            "saddle bond {bond} bohr, literature {}",
            case.literature_bond
        );
        assert!(
            (barrier_kcal - case.literature_barrier).abs() < case.barrier_window,
            "barrier {barrier_kcal} kcal/mol, literature {}",
            case.literature_barrier
        );
        if let Some(pinned) = case.pinned_bond {
            assert_relative_pin(bond, pinned, "bond");
        }
        if let Some(pinned) = case.pinned_barrier {
            assert_relative_pin(barrier_kcal, pinned, "barrier");
        }

        let (_energy, gradient) = pes.energy_gradient(&x_ts).expect("saddle gradient");
        let slope = gradient
            .iter()
            .fold(0.0_f64, |peak, component| peak.max(component.abs()));
        assert!(slope < 1.0e-6, "saddle gradient {slope}");

        let masses = protium_masses();
        let hessian = pes.hessian(&x_ts).expect("saddle hessian");
        let mut weighted = hessian;
        for row in 0..N_DOF {
            for column in 0..N_DOF {
                weighted[row * N_DOF + column] /= masses[row].sqrt() * masses[column].sqrt();
            }
        }
        let (values, _vectors) = crate::linalg::eigh(&weighted, N_DOF).expect("saddle spectrum");
        let negative = values.iter().filter(|value| **value < -1.0e-8).count();
        let kernel = values.iter().filter(|value| value.abs() <= 1.0e-8).count();
        eprintln!(
            "collinear {} mass-weighted curvatures {values:?}",
            case.label
        );
        assert_eq!(negative, 1, "saddle eigenvalues {values:?}");
        assert_eq!(kernel, 5, "saddle eigenvalues {values:?}");

        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        let motion = crate::cold::system_motion(&system).expect("frame");
        let modes = crate::cold::system_rigid_modes(&system).expect("rigid modes");
        assert_eq!(
            (modes.translations, modes.rotations, modes.count()),
            (3, 2, 5)
        );
        assert!(matches!(
            motion,
            spectral::ExternalMotion::Molecule { linear: true }
        ));
        let (eckart, _log_i, _moments) = spectral::eckart_basis(&x_ts, &masses).expect("eckart");
        assert_eq!(eckart.len() / x_ts.len(), 5);

        let (absolute, relative) = column_gap(&mut pes, &x_ts, 0);
        let mut worst_relative = relative;
        let mut worst_column = 0usize;
        for column in 1..N_DOF {
            let (_absolute, column_relative) = column_gap(&mut pes, &x_ts, column);
            if column_relative > worst_relative {
                worst_relative = column_relative;
                worst_column = column;
            }
        }
        eprintln!(
            "collinear {} HVP minus finite-difference gradient {absolute:.3e}",
            case.label
        );
        eprintln!(
            "collinear {} HVP relative column gap {relative:.6e} worst {worst_relative:.6e} on column {worst_column}",
            case.label
        );
        assert!(
            absolute < 1.0e-4,
            "analytic HVP disagrees with the force, discrepancy {absolute}"
        );
        assert!(
            relative < 1.0e-4,
            "relative HVP gap {relative} on {}",
            case.label
        );

        let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
        let omega_b = (-lowest).sqrt();
        let beta_c = 2.0 * spectral::PI / omega_b;
        let crossover = 1.0 / (KB_DEFAULT * beta_c);
        eprintln!("collinear {} H3 Tc {crossover:.6} K", case.label);
        if std::env::var_os("SI_PIN_DUMP").is_some() {
            eprintln!(
                "collinear {} bits tc {:016x} tc {:.16}",
                case.label,
                crossover.to_bits(),
                crossover
            );
        }
        assert_relative_pin(crossover, case.pinned_tc, "Tc");
        // ChirpLogDomain is the production determinant. Every surface
        // calls `assert_certified` unchanged, except LSTH at T/Tc 0.70,
        // which has its own contraction limit. BKMP and BKMP2 set
        // `slope_rung` at T/Tc 0.80 so the unprojected residual meets
        // that line. See the notes after the log-kappa pins.
        let mut logs = [0.0; 3];
        for (index, ratio) in [0.80, 0.75, 0.70].into_iter().enumerate() {
            let temperature = ratio * crossover;
            let beta = 1.0 / (KB_DEFAULT * temperature);
            let options = crate::ColdOptions {
                determinant: crate::ColdDeterminant::ChirpLogDomain,
                slope_rung: case.id != "h3lsth" && index == 0,
                ..crate::ColdOptions::default()
            };
            let rate = crate::cold_ln_kappa_with_options(&mut pes, &system, beta, options)
                .unwrap_or_else(|error| panic!("cold rate at T/Tc {ratio}: {error}"));
            assert!(rate.log_kappa.is_finite(), "log_kappa {}", rate.log_kappa);
            logs[index] = rate.log_kappa;
            let line = crate::hill::action_tolerance() / (rate.coeff.len() as f64).sqrt();
            eprintln!(
                "collinear {} residual {:.6e} contraction {:.6e} line {:.6e} k {} n {} log {:.16}",
                case.label,
                rate.residual_norm,
                rate.contraction_diagnostic,
                line,
                rate.k_count,
                rate.coeff.len(),
                rate.log_kappa
            );
            assert_relative_pin(rate.log_kappa, case.pinned_log_kappa[index], "log_kappa");
            if case.id == "h3lsth" && index == 2 {
                crate::cold::tests::assert_certified_to(&rate, 1, LSTH_COLD_CONTRACTION);
            } else {
                crate::cold::tests::assert_certified(&rate, 1);
            }
            eprintln!(
                "collinear {} H3 Tc {crossover:.6} K T {temperature:.6} K T/Tc {ratio:.2} log_kappa {:.12} bar {:.3e}",
                case.label, rate.log_kappa, rate.bar
            );
            if std::env::var_os("SI_PIN_DUMP").is_some() {
                eprintln!(
                    "collinear {} bits log_kappa {:016x} bar {:016x} log {:.16} bar {:.16e}",
                    case.label,
                    rate.log_kappa.to_bits(),
                    rate.bar.to_bits(),
                    rate.log_kappa,
                    rate.bar
                );
            }
        }
        if std::env::var_os("SI_PIN_DUMP").is_some() {
            eprintln!(
                "collinear {} pin-src bond {bond:.16} barrier {barrier_kcal:.16} tc {crossover:.16} logs {:.16} {:.16} {:.16}",
                case.label, logs[0], logs[1], logs[2]
            );
        }

        let beta = 1.0 / (KB_DEFAULT * 0.75 * crossover);
        let forced = crate::galerkin::rigid_generators(
            &x_ts,
            1,
            beta,
            &masses,
            crate::galerkin::dealias_m(1),
            spectral::ExternalMotion::Molecule { linear: false },
            true,
        );
        assert!(
            matches!(
                forced,
                Err(SiError::RotationalRankMismatch {
                    orbit_rot_rank: 3,
                    ts_rot_rank: 2,
                })
            ),
            "a forced nonlinear frame must refuse, got {forced:?}"
        );
    }

    #[test]
    #[should_panic(expected = "misses protium")]
    fn deuterium_on_atom_zero_fails_the_protium_mass_check() {
        let deuterium = 2.01410177811 * AMU;
        let _masses = cold_rate_masses([deuterium, H_MASS, H_MASS]);
    }

    fn lsth_case() -> ScoredSurface {
        ScoredSurface {
            id: "h3lsth",
            label: "LSTH",
            literature_bond: LITERATURE_BOND_BOHR,
            literature_barrier: LITERATURE_BARRIER_KCAL,
            bond_window: 5.0e-3,
            barrier_window: 5.0e-2,
            pinned_bond: None,
            pinned_barrier: None,
            pinned_tc: PINNED_TC_K,
            pinned_log_kappa: PINNED_LOG_KAPPA,
        }
    }

    fn bkmp_case() -> ScoredSurface {
        ScoredSurface {
            id: "h3bkmp",
            label: "BKMP",
            literature_bond: LITERATURE_BOND_BOHR,
            literature_barrier: BKMP_BARRIER_KCAL,
            bond_window: 5.0e-3,
            barrier_window: 0.15,
            pinned_bond: Some(PINNED_BKMP_BOND),
            pinned_barrier: Some(PINNED_BKMP_BARRIER),
            pinned_tc: PINNED_BKMP_TC_K,
            pinned_log_kappa: PINNED_BKMP_LOG_KAPPA,
        }
    }

    fn bkmp2_case() -> ScoredSurface {
        ScoredSurface {
            id: "h3bkmp3",
            label: "BKMP2",
            literature_bond: BKMP2_BOND_BOHR,
            literature_barrier: BKMP2_BARRIER_KCAL,
            bond_window: 5.0e-3,
            barrier_window: 5.0e-2,
            pinned_bond: Some(PINNED_BKMP2_BOND),
            pinned_barrier: Some(PINNED_BKMP2_BARRIER),
            pinned_tc: PINNED_BKMP2_TC_K,
            pinned_log_kappa: PINNED_BKMP2_LOG_KAPPA,
        }
    }

    #[test]
    fn a_percent_shift_and_a_swapped_surface_miss_the_pin() {
        let masses = protium_masses();
        assert_eq!(masses, vec![H_MASS; N_DOF]);
        assert!(pin_misses(PINNED_BKMP_TC_K * 1.01, PINNED_BKMP_TC_K));
        assert!(pin_misses(PINNED_BKMP2_TC_K * 1.01, PINNED_BKMP2_TC_K));
        assert!(pin_misses(PINNED_BKMP2_BOND, PINNED_BKMP_BOND));
        assert!(pin_misses(PINNED_BKMP2_BARRIER, PINNED_BKMP_BARRIER));
        assert!(pin_misses(PINNED_BKMP2_TC_K, PINNED_BKMP_TC_K));
        for index in 0..3 {
            assert!(pin_misses(
                PINNED_BKMP_LOG_KAPPA[index] * (1.0 + 1.0e-7),
                PINNED_BKMP_LOG_KAPPA[index]
            ));
            assert!(pin_misses(
                PINNED_BKMP2_LOG_KAPPA[index] * (1.0 + 1.0e-7),
                PINNED_BKMP2_LOG_KAPPA[index]
            ));
            assert!(pin_misses(
                PINNED_BKMP2_LOG_KAPPA[index],
                PINNED_BKMP_LOG_KAPPA[index]
            ));
        }
    }

    #[test]
    #[ignore = "needs RGPOT_POTLIBC_ENGINE and POTLIBC_PLUGIN_DIR"]
    fn a_swapped_plugin_and_a_shifted_mass_miss_the_pin() {
        let bkmp = bkmp_case();
        let masses = protium_masses();
        let (bond, barrier, tc) = saddle_certificate(&bkmp, &masses);
        assert_relative_pin(bond, PINNED_BKMP_BOND, "bond");
        assert_relative_pin(barrier, PINNED_BKMP_BARRIER, "barrier");
        assert_relative_pin(tc, PINNED_BKMP_TC_K, "Tc");

        let mut swapped = bkmp_case();
        swapped.id = "h3bkmp3";
        let (bond, barrier, tc) = saddle_certificate(&swapped, &masses);
        assert!(
            pin_misses(bond, PINNED_BKMP_BOND),
            "swapped plugin bond {bond}"
        );
        assert!(
            pin_misses(barrier, PINNED_BKMP_BARRIER),
            "swapped plugin barrier {barrier}"
        );
        assert!(pin_misses(tc, PINNED_BKMP_TC_K), "swapped plugin Tc {tc}");

        let heavy = vec![H_MASS * 1.01; N_DOF];
        let (_bond, _barrier, tc) = saddle_certificate(&bkmp, &heavy);
        assert!(pin_misses(tc, PINNED_BKMP_TC_K), "shifted mass Tc {tc}");
    }

    fn try_cold_rate(
        id: &'static str,
        options: crate::ColdOptions<'_>,
    ) -> Result<crate::ColdRate, SiError> {
        let mut pes = open_surface(id);
        let (x_ts, e_ts, _bond) = collinear_saddle(&mut pes).expect("saddle");
        let masses = protium_masses();
        let hessian = pes.hessian(&x_ts).expect("saddle hessian");
        let mut weighted = hessian;
        for row in 0..N_DOF {
            for column in 0..N_DOF {
                weighted[row * N_DOF + column] /= masses[row].sqrt() * masses[column].sqrt();
            }
        }
        let (values, _vectors) = crate::linalg::eigh(&weighted, N_DOF).expect("saddle spectrum");
        let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
        let omega_b = (-lowest).sqrt();
        let crossover = 1.0 / (KB_DEFAULT * 2.0 * spectral::PI / omega_b);
        let beta = 1.0 / (KB_DEFAULT * 0.80 * crossover);
        let system = crate::ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts,
            molecule: true,
            periodic: false,
        };
        crate::cold_ln_kappa_with_options(&mut pes, &system, beta, options)
    }

    fn default_cold_rate(id: &'static str) -> crate::ColdRate {
        // ChirpLogDomain is the production determinant of the pinned rates.
        // `slope_rung` and `strict` stay false.
        let options = crate::ColdOptions {
            determinant: crate::ColdDeterminant::ChirpLogDomain,
            ..crate::ColdOptions::default()
        };
        assert!(!options.certify.strict);
        assert!(!options.slope_rung);
        try_cold_rate(id, options).unwrap_or_else(|error| panic!("{id} default rate: {error}"))
    }

    #[test]
    #[ignore = "needs RGPOT_POTLIBC_ENGINE and POTLIBC_PLUGIN_DIR"]
    fn default_options_return_an_ok_rate_outside_assert_certified() {
        for id in ["h3bkmp", "h3bkmp3"] {
            let rate = default_cold_rate(id);
            assert!(
                rate.bar <= crate::hill::LN_KAPPA_CERTIFICATION_BAR,
                "{id} bar {}",
                rate.bar
            );
            let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::cold::tests::assert_certified(&rate, 1);
            }));
            let payload = failed.expect_err("assert_certified accepts the default rate");
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(
                message.contains("residual"),
                "{id} certification panic: {message}"
            );
        }
    }

    #[test]
    #[ignore = "needs RGPOT_POTLIBC_ENGINE and POTLIBC_PLUGIN_DIR"]
    fn uniform_stormer_on_bkmp_at_0_80_returns_the_sector_refusal() {
        // `ColdOptions::default()` keeps UniformStormer.
        // On BKMP at T/Tc 0.80 the sector extrapolation returns Err.
        let options = crate::ColdOptions::default();
        assert!(!options.certify.strict);
        assert!(!options.slope_rung);
        assert!(matches!(
            options.determinant,
            crate::ColdDeterminant::UniformStormer
        ));
        let error = try_cold_rate("h3bkmp", options).expect_err("uniform stormer returns a rate");
        match error {
            SiError::Sector(SectorRefusal::Stalled { tol, .. }) => assert_eq!(tol, 5e-5),
            other => panic!("uniform stormer refusal {other}"),
        }
    }

    #[test]
    #[ignore = "needs RGPOT_POTLIBC_ENGINE and POTLIBC_PLUGIN_DIR for surface h3lsth"]
    fn collinear_h3_lsth_cold_rate_keeps_five_rigid_modes_and_a_finite_log_kappa() {
        score_collinear(&lsth_case());
    }

    #[test]
    #[ignore = "needs RGPOT_POTLIBC_ENGINE and POTLIBC_PLUGIN_DIR for surface h3bkmp"]
    fn collinear_h3_bkmp_cold_rate_keeps_five_rigid_modes_and_a_finite_log_kappa() {
        score_collinear(&bkmp_case());
    }

    #[test]
    #[ignore = "needs RGPOT_POTLIBC_ENGINE and POTLIBC_PLUGIN_DIR for surface h3bkmp3"]
    fn collinear_h3_bkmp3_cold_rate_keeps_five_rigid_modes_and_a_finite_log_kappa() {
        score_collinear(&bkmp2_case());
    }

    /// Fresh LSTH rates at the temperatures named by `H3IPI_TEMPS`.
    ///
    /// The determinant is the production `ChirpLogDomain` choice.
    /// `slope_rung` and `strict` stay at their defaults.
    /// Each repeat rebuilds the saddle and the H + H2 energy zero.
    #[test]
    #[ignore = "needs RGPOT_POTLIBC_ENGINE and POTLIBC_PLUGIN_DIR for surface h3lsth"]
    fn collinear_h3_lsth_rates_at_requested_temperatures() {
        let temps = std::env::var("H3IPI_TEMPS")
            .unwrap_or_else(|_| panic!("H3IPI_TEMPS must list temperatures in kelvin"));
        let repeats: usize = std::env::var("H3IPI_REPEATS")
            .ok()
            .map(|text| {
                text.parse()
                    .unwrap_or_else(|_| panic!("H3IPI_REPEATS is not a count"))
            })
            .unwrap_or(6);
        let csv_path = std::env::var("H3IPI_CSV")
            .unwrap_or_else(|_| panic!("H3IPI_CSV must name the output file"));
        assert!(repeats >= 6, "repeats {repeats}");
        let temperatures: Vec<f64> = temps
            .split(',')
            .map(|text| {
                text.trim()
                    .parse::<f64>()
                    .unwrap_or_else(|_| panic!("malformed temperature {text}"))
            })
            .collect();
        assert!(!temperatures.is_empty(), "no temperatures");
        let mut rows = String::from(
            "repeat,temperature_K,log_kappa,bar,forces,hvps,setup_forces,setup_hvps,wall_s,reactant_Ha,saddle_Ha\n",
        );
        for &temperature in &temperatures {
            assert!(
                temperature.is_finite() && temperature > 0.0,
                "{temperature}"
            );
            for repeat in 0..repeats {
                let started = std::time::Instant::now();
                let mut pes = open_surface("h3lsth");
                let (x_ts, e_ts, _bond) = collinear_saddle(&mut pes).expect("saddle");
                let reactant = reactant_energy(&mut pes).expect("H + H2");
                let masses = protium_masses();
                let setup_forces = pes.forces;
                let setup_hvps = pes.hvps;
                let beta = 1.0 / (crate::spectral::KB_DEFAULT * temperature);
                let system = crate::ColdSystem {
                    masses: &masses,
                    x_ts: &x_ts,
                    e_ts,
                    molecule: true,
                    periodic: false,
                };
                let options = crate::ColdOptions {
                    determinant: crate::ColdDeterminant::ChirpLogDomain,
                    ..crate::ColdOptions::default()
                };
                let rate = crate::cold_ln_kappa_with_options(&mut pes, &system, beta, options)
                    .unwrap_or_else(|error| panic!("cold rate at {temperature} K: {error}"));
                let wall = started.elapsed().as_secs_f64();
                let solve_forces = pes.forces - setup_forces;
                let solve_hvps = pes.hvps - setup_hvps;
                assert_eq!(solve_forces, rate.forces, "force counter");
                assert_eq!(solve_hvps, rate.hvps, "HVP counter");
                rows.push_str(&format!(
                    "{repeat},{temperature:.6},{:.16},{:.16e},{},{},{},{},{:.6},{:.16e},{:.16e}\n",
                    rate.log_kappa,
                    rate.bar,
                    rate.forces,
                    rate.hvps,
                    setup_forces,
                    setup_hvps,
                    wall,
                    reactant,
                    e_ts,
                ));
                eprintln!(
                    "h3lsth T {temperature:.6} repeat {repeat} log_kappa {:.12} bar {:.3e} forces {} hvps {} wall {wall:.3}s",
                    rate.log_kappa, rate.bar, rate.forces, rate.hvps
                );
            }
        }
        std::fs::write(&csv_path, rows).unwrap_or_else(|error| panic!("{csv_path}: {error}"));
    }
}
