//! Checks against closed forms, against ring polymers, and of the refusals.

use std::f64::consts::PI;

use ndarray::{arr1, arr2, Array2};
use rgsafemath_core::exact_dot_f64;

use super::mesh::{surface, surface_hessians, weighted_square};
use super::newton::{ActionGradient, DiscreteAction};
use super::path_hessian::PathHessian;
use super::*;
use crate::error::{Gamma2Refusal, PathCurvatureRefusal};
use crate::golden::{golden_rule_rate, GoldenOptions, GoldenRuleRate, GoldenSeed, SegmentBasis};
use crate::pes::{CallbackPes, DirectionalProduct, PesDeriv};

mod broken;
mod error_bars;
mod many_modes;
mod sparse;
mod starts;

/// Energy, gradient and row-major Hessian at one point.
type PointValues = (f64, Vec<f64>, Vec<f64>);

/// Batched surface from a function of one point.
fn surface_from(
    values: impl Fn(&[f64]) -> PointValues,
) -> CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv> {
    CallbackPes::new(move |xs: &[f64], _: usize, d: usize, deriv: u8| {
        let (mut energy, mut gradient, mut hessian) = (Vec::new(), Vec::new(), Vec::new());
        for x in xs.chunks_exact(d) {
            let (e, g, h) = values(x);
            energy.push(e);
            gradient.extend(g);
            hessian.extend(h);
        }
        PesDeriv {
            energy,
            gradient: (deriv >= 1).then_some(gradient),
            hessian: (deriv >= 2).then_some(hessian),
        }
    })
}

fn assert_close(what: &str, got: f64, expected: f64, tolerance: f64) {
    let difference = got - expected;
    assert!(
        difference.abs() <= tolerance,
        "{what}: {got} instead of {expected}, difference {difference:.2e} above {tolerance:.0e}"
    );
}

/// Two harmonic surfaces with common normal modes. The first two coordinates
/// may be turned by `angle` against the modes.
#[derive(Clone)]
struct Wells {
    masses: Vec<f64>,
    omega: [Vec<f64>; 2],
    centre: [Vec<f64>; 2],
    epsilon: f64,
    delta: f64,
    hbar: f64,
    beta: f64,
    angle: f64,
}

/// Closed form of the instanton rate.
struct Exact {
    log_rate: f64,
    action: f64,
    tau: f64,
    hop: Vec<f64>,
}

impl Wells {
    /// One mode of unit mass and frequency with wells at `-xi` and `xi`.
    fn new(xi: f64, epsilon: f64, beta: f64) -> Self {
        Self {
            masses: vec![1.0],
            omega: [vec![1.0], vec![1.0]],
            centre: [vec![-xi], vec![xi]],
            epsilon,
            delta: 0.05,
            hbar: 1.0,
            beta,
            angle: 0.0,
        }
    }

    fn with_mode(mut self, omega: [f64; 2], centre: [f64; 2]) -> Self {
        self.masses.push(1.0);
        for s in 0..2 {
            self.omega[s].push(omega[s]);
            self.centre[s].push(centre[s]);
        }
        self
    }

    /// The same problem in a unit of mass, energy and action that is `scale`
    /// times as large.
    fn in_units(mut self, scale: f64) -> Self {
        self.masses.iter_mut().for_each(|mass| *mass *= scale);
        self.epsilon *= scale;
        self.delta *= scale;
        self.hbar *= scale;
        self.beta /= scale;
        self
    }

    fn turn(&self, x: &[f64], angle: f64) -> Vec<f64> {
        let mut turned = x.to_vec();
        if angle != 0.0 {
            let (sin, cos) = angle.sin_cos();
            turned[0] = cos * x[0] + sin * x[1];
            turned[1] = cos * x[1] - sin * x[0];
        }
        turned
    }

    fn surface(&self, s: usize) -> CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv> {
        let wells = self.clone();
        let n = self.masses.len();
        let shift = if s == 0 { 0.0 } else { -self.epsilon };
        let stiffness: Vec<f64> = (0..n)
            .map(|a| self.masses[a] * self.omega[s][a].powi(2))
            .collect();
        let axes: Vec<Vec<f64>> = (0..n)
            .map(|j| {
                let mut axis = vec![0.0; n];
                axis[j] = 1.0;
                self.turn(&axis, self.angle)
            })
            .collect();
        surface_from(move |x| {
            let away: Vec<f64> = wells
                .turn(x, wells.angle)
                .iter()
                .zip(&wells.centre[s])
                .map(|(q, centre)| q - centre)
                .collect();
            let force: Vec<f64> = stiffness.iter().zip(&away).map(|(k, q)| k * q).collect();
            let energy = shift + 0.5 * force.iter().zip(&away).map(|(f, q)| f * q).sum::<f64>();
            let hessian = axes
                .iter()
                .flat_map(|row| {
                    axes.iter().map(|column| {
                        (0..n)
                            .map(|a| stiffness[a] * row[a] * column[a])
                            .sum::<f64>()
                    })
                })
                .collect();
            (energy, wells.turn(&force, -wells.angle), hessian)
        })
    }

    fn pair(&self) -> DiabaticPair<impl Pes, impl Pes> {
        self.pair_of(self.surface(0), self.surface(1))
    }

    fn pair_of<R: Pes, P: Pes>(&self, reactant: R, product: P) -> DiabaticPair<R, P> {
        let period = self.beta * self.hbar;
        DiabaticPair::new(
            reactant,
            product,
            self.delta,
            self.hbar,
            self.masses.clone(),
            period,
        )
        .unwrap()
    }

    /// Relaxed action at a split `tau` and its two derivatives.
    ///
    /// The folded path from `x` costs `A_s (x - c_s)^2` on surface `s` with
    /// `A_s = m w_s tanh(w_s tau_s / 2)`, so the best hop leaves
    /// `A_0 A_1 / (A_0 + A_1) (c_0 - c_1)^2`.
    fn action(&self, tau: f64) -> [f64; 3] {
        let times = [tau, self.beta * self.hbar - tau];
        let mut sums = [-self.epsilon * times[1], self.epsilon, 0.0];
        for (a, mass) in self.masses.iter().enumerate() {
            let [(p, dp, ddp), (q, dq, ddq)] = [0, 1].map(|s| {
                let w = self.omega[s][a];
                let u = 0.5 * w * times[s];
                let slope = 0.5 * mass * w * w * u.cosh().powi(-2);
                let sign = if s == 0 { 1.0 } else { -1.0 };
                (mass * w * u.tanh(), sign * slope, -w * u.tanh() * slope)
            });
            let distance = (self.centre[0][a] - self.centre[1][a]).powi(2);
            let total = p + q;
            let rise = dp * q * q + dq * p * p;
            let bend = ddp * q * q + ddq * p * p + 2.0 * dp * dq * total;
            sums[0] += distance * p * q / total;
            sums[1] += distance * rise / total.powi(2);
            sums[2] += distance * (bend / total.powi(2) - 2.0 * rise * (dp + dq) / total.powi(3));
        }
        sums
    }

    fn exact(&self) -> Exact {
        let period = self.beta * self.hbar;
        let slope = |tau: f64| self.action(tau)[1];
        let (mut low, mut high) = (0.0, period);
        while slope(high) > 0.0 {
            (low, high) = (high, high + period);
        }
        while slope(low) < 0.0 {
            (low, high) = (low - period, low);
        }
        for _ in 0..200 {
            let middle = 0.5 * (low + high);
            if slope(middle) > 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        let tau = 0.5 * (low + high);
        let [action, _, curvature] = self.action(tau);
        let log_sinh = |u: f64| u.abs() + (-0.5 * (-2.0 * u.abs()).exp_m1()).ln();
        let mut log_rate = 0.5 * (2.0 * PI * self.hbar).ln() + 2.0 * (self.delta / self.hbar).ln()
            - 0.5 * (-curvature).ln()
            - action / self.hbar;
        let mut hop = Vec::new();
        for (a, mass) in self.masses.iter().enumerate() {
            let w = [self.omega[0][a], self.omega[1][a]];
            let u = [0.5 * w[0] * tau, 0.5 * w[1] * (period - tau)];
            let even = w[0] * u[0].tanh() + w[1] * u[1].tanh();
            let odd = w[0] / u[0].tanh() + w[1] / u[1].tanh();
            log_rate += 0.5
                * ((w[0] * w[1]).ln()
                    - log_sinh(2.0 * u[0])
                    - log_sinh(2.0 * u[1])
                    - (even * odd).abs().ln());
            log_rate += 2.0_f64.ln() + log_sinh(0.5 * w[0] * period);
            let pull = [mass * w[0] * u[0].tanh(), mass * w[1] * u[1].tanh()];
            hop.push(
                (pull[0] * self.centre[0][a] + pull[1] * self.centre[1][a]) / (pull[0] + pull[1]),
            );
        }
        Exact {
            log_rate,
            action,
            tau,
            hop,
        }
    }

    /// A start beside the exact path, with the exact reactant minimum.
    fn seed(&self, exact: &Exact, offset: f64) -> LobattoGoldenSeed {
        let mut hop = exact.hop.clone();
        hop[0] += offset;
        LobattoGoldenSeed {
            hop: self.turn(&hop, -self.angle),
            tau: exact.tau + offset * self.beta * self.hbar / 4.0,
            reactant: self.turn(&self.centre[0], -self.angle),
            reactant_energy_override: None,
            turning_reactant: None,
            turning_product: None,
        }
    }

    fn assert_exact(&self, what: &str, options: &LobattoGoldenOptions, tolerance: f64) {
        let exact = self.exact();
        let seed = self.seed(&exact, 0.1);
        let got = lobatto_golden_rule_rate(&mut self.pair(), &seed, options)
            .unwrap_or_else(|error| panic!("{what}: {error}"));
        assert!(got.orbit.residual() <= got.orbit.tolerance(), "{what}");
        assert_close(
            &format!("{what}, ln k"),
            got.log_rate,
            exact.log_rate,
            tolerance,
        );
        let scale = self.hbar.max(exact.action.abs());
        assert_close(
            &format!("{what}, action"),
            got.orbit.action() / scale,
            exact.action / scale,
            0.1 * tolerance,
        );
    }

    /// Start of [`golden_rule_rate`] with a hop and a reactant on the first mode.
    fn golden_seed(&self, hop: f64, tau: f64, reactant: f64) -> GoldenSeed {
        let along_first_mode = |value: f64| {
            let mut x = vec![0.0; self.masses.len()];
            x[0] = value;
            x
        };
        GoldenSeed {
            hop: along_first_mode(hop),
            tau,
            coefficients: [Vec::new(), Vec::new()],
            reactant: along_first_mode(reactant),
        }
    }

    /// Rate of the pair through [`golden_rule_rate`] with [`two_elements`].
    fn golden(&self, hop: f64, tau: f64, reactant: f64) -> Result<GoldenRuleRate, SiError> {
        let seed = self.golden_seed(hop, tau, reactant);
        golden_rule_rate(&mut self.pair(), &seed, &two_elements())
    }
}

/// [`golden_rule_rate`] with two elements of degree 8 per surface.
fn two_elements() -> GoldenOptions {
    let basis = SegmentBasis::Lobatto {
        elements: 2,
        degree: 8,
    };
    GoldenOptions::new(12, basis).unwrap()
}

#[test]
fn harmonic_rates_match_the_closed_form() {
    let options = LobattoGoldenOptions::default();
    // The reorganization energy is 2, so the last two are inverted.
    for (epsilon, beta) in [
        (0.0, 2.0),
        (0.0, 4.0),
        (0.0, 8.0),
        (0.5, 4.0),
        (6.0, 4.0),
        (-6.0, 4.0),
    ] {
        Wells::new(1.0, epsilon, beta).assert_exact(
            &format!("epsilon {epsilon}, beta {beta}"),
            &options,
            1e-12,
        );
    }
    let mut stiffer = Wells::new(1.0, 0.3, 4.0);
    stiffer.omega[1] = vec![1.4];
    stiffer.assert_exact("different frequencies", &options, 1e-12);

    let mut scaled = Wells::new(1.0, 0.4, 5.0);
    scaled.masses = vec![2.5];
    scaled.omega = [vec![1.3], vec![1.3]];
    scaled.hbar = 0.3;
    scaled.assert_exact("other mass, frequency and hbar", &options, 1e-12);

    for epsilon in [0.5, 6.0] {
        let mut modes = Wells::new(1.0, epsilon, 4.0)
            .with_mode([1.7, 1.2], [0.2, -0.3])
            .with_mode([0.6, 0.9], [-0.1, 0.4]);
        modes.hbar = 0.8;
        modes.assert_exact(&format!("three modes, epsilon {epsilon}"), &options, 1e-11);
    }
}

#[test]
fn stiff_modes_do_not_change_the_accuracy() {
    let options = LobattoGoldenOptions::default();
    let bare = Wells::new(1.0, 0.5, 4.0);
    for omega in [10.0, 30.0, 100.0] {
        let mut wells = bare.clone().with_mode([omega; 2], [0.0; 2]);
        wells.angle = 0.6;
        assert_close(
            "closed form",
            wells.exact().log_rate,
            bare.exact().log_rate,
            1e-12,
        );
        wells.assert_exact(&format!("spectator of frequency {omega}"), &options, 1e-10);
    }
}

#[test]
fn low_temperature_keeps_the_accuracy_of_the_path() {
    for beta in [50.0, 100.0, 400.0] {
        let options = LobattoGoldenOptions {
            elements_reactant: (beta / 8.0) as usize,
            degree: 12,
            ..Default::default()
        };
        Wells::new(1.0, 0.5, beta).assert_exact(&format!("beta {beta}"), &options, 1e-9);
    }
}

type ModelSurface = Box<dyn Fn(&[f64]) -> PointValues + Send>;

/// Harmonic well and a repulsive wall that is lower by `epsilon`.
fn predissociation(epsilon: f64) -> [ModelSurface; 2] {
    [
        Box::new(|x| (0.5 * x[0] * x[0], vec![x[0]], vec![1.0])),
        Box::new(move |x| {
            let wall = (-0.4 * (x[0] - 5.0)).exp();
            (2.0 * wall - epsilon, vec![-0.8 * wall], vec![0.32 * wall])
        }),
    ]
}

fn predissociation_seed(hop: f64, tau: f64) -> LobattoGoldenSeed {
    LobattoGoldenSeed {
        hop: vec![hop],
        tau,
        reactant: vec![0.0],
        reactant_energy_override: None,
        turning_reactant: None,
        turning_product: None,
    }
}

#[test]
fn predissociation_converges_with_the_degree() {
    for (epsilon, seed) in [
        (0.0, predissociation_seed(2.3, 1.2)),
        (20.0, predissociation_seed(-1.5, 4.2)),
    ] {
        let solve = |elements: usize, degree: usize| {
            let [well, wall] = predissociation(epsilon).map(surface_from);
            let mut pair = DiabaticPair::new(well, wall, 0.01, 1.0, vec![1.0], 3.0).unwrap();
            let options = LobattoGoldenOptions {
                elements_reactant: elements,
                elements_product: elements,
                degree,
                ..Default::default()
            };
            lobatto_golden_rule_rate(&mut pair, &seed, &options).unwrap()
        };
        let fine = solve(4, 12);
        let gaps = [4, 6, 8].map(|degree| (solve(1, degree).log_rate - fine.log_rate).abs());
        assert!(gaps[2] < 1e-10, "epsilon {epsilon}: {gaps:?}");
        assert!(gaps[1] < 0.05 * gaps[0], "epsilon {epsilon}: {gaps:?}");
        assert_eq!(
            fine.orbit.tau() > 3.0,
            epsilon > 10.0,
            "tau {}",
            fine.orbit.tau()
        );
    }
}

/// Atoms with an anharmonic spring between every two, in the order of the pairs
/// `(0, 1), (0, 2), ..., (1, 2), ...`. Nothing holds the molecule, so it has six rigid
/// motions.
fn molecule<const PAIRS: usize>(
    atoms: usize,
    lengths: [f64; PAIRS],
    springs: [f64; PAIRS],
    shift: f64,
) -> CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv> {
    let n = 3 * atoms;
    let pairs = (0..atoms).flat_map(|i| (i + 1..atoms).map(move |j| (i, j)));
    let pairs: Vec<(usize, usize)> = pairs.collect();
    assert_eq!(pairs.len(), PAIRS);
    surface_from(move |x| {
        let (mut energy, mut gradient, mut hessian) = (shift, vec![0.0; n], vec![0.0; n * n]);
        for (bond, &(i, j)) in pairs.iter().enumerate() {
            let k = springs[bond];
            let r: Vec<f64> = (0..3).map(|c| x[3 * i + c] - x[3 * j + c]).collect();
            let length = weighted_square(&[1.0; 3], &r).sqrt();
            let stretch = length - lengths[bond];
            energy += k * stretch * stretch * (0.5 + 0.05 * stretch);
            let force = k * stretch * (1.0 + 0.15 * stretch);
            let stiffness = k * (1.0 + 0.3 * stretch);
            for a in 0..3 {
                gradient[3 * i + a] += force * r[a] / length;
                gradient[3 * j + a] -= force * r[a] / length;
                for b in 0..3 {
                    let along = r[a] * r[b] / (length * length);
                    let across = if a == b { 1.0 - along } else { -along };
                    let block = stiffness * along + force / length * across;
                    for (p, q, sign) in [(i, i, 1.0), (j, j, 1.0), (i, j, -1.0), (j, i, -1.0)] {
                        hessian[(3 * p + a) * n + 3 * q + b] += sign * block;
                    }
                }
            }
        }
        (energy, gradient, hessian)
    })
}

fn triangle_pair() -> DiabaticPair<impl Pes, impl Pes> {
    let masses = [12.0, 1.0, 16.0]
        .iter()
        .flat_map(|&mass| [mass; 3])
        .collect();
    DiabaticPair::new(
        molecule(3, [1.5, 2.0, 2.6], [2.0, 1.5, 1.2], 0.0),
        molecule(3, [2.2, 2.3, 2.0], [1.8, 1.6, 1.4], -0.1),
        0.02,
        1.0,
        masses,
        4.0,
    )
    .unwrap()
}

fn triangle_seed() -> LobattoGoldenSeed {
    let reactant = vec![0.0, 0.0, 0.0, 1.5, 0.0, 0.0, -0.17, 1.9927619024861, 0.0];
    let hop = vec![0.0, 0.0, 0.0, 1.85, 0.0, 0.0, 0.40, 2.05, 0.0];
    LobattoGoldenSeed {
        tau: 2.0,
        reactant_energy_override: None,
        turning_reactant: Some(reactant.clone()),
        turning_product: Some(hop.clone()),
        reactant,
        hop,
    }
}

fn free_molecule() -> LobattoGoldenOptions {
    LobattoGoldenOptions {
        free_cartesian: true,
        spin_degeneracy_reactant: 3.0,
        ..Default::default()
    }
}

#[test]
fn a_free_molecule_matches_ring_polymers() {
    let (seed, options) = (triangle_seed(), free_molecule());
    let panels = lobatto_golden_rule_rate(&mut triangle_pair(), &seed, &options).unwrap();
    assert_eq!(panels.dtn.rigid_modes, 6);
    let ring = |beads: usize| {
        rpi_golden_rule_rate(&mut triangle_pair(), &seed, [beads; 2], &options)
            .unwrap()
            .log_rate
    };
    // The ring polymer is second order in the time step.
    let limit = (4.0 * ring(32) - ring(16)) / 3.0;
    assert_close("ln k", panels.log_rate, limit, 5e-5);
}

/// The determinant with the hop in it is the same number in either order.
#[test]
fn a_held_hop_gives_the_rate_of_a_relaxed_one() {
    let relaxed = free_molecule();
    let held = LobattoGoldenOptions {
        hop_held: true,
        ..relaxed.clone()
    };
    let rate = |options: &LobattoGoldenOptions| {
        lobatto_golden_rule_rate(&mut triangle_pair(), &triangle_seed(), options).unwrap()
    };
    let (relaxed, held) = (rate(&relaxed), rate(&held));
    assert_close("ln k", held.log_rate, relaxed.log_rate, 1e-9);
    assert!((held.tau_curvature / relaxed.tau_curvature - 1.0).abs() > 0.01);
    let bars = [&held, &relaxed].map(|rate| rate.error.total().unwrap());
    assert!(bars[0] < 2.0 * bars[1] + 1e-9, "{bars:?}");
}

#[test]
fn rigid_motions_of_a_path_do_no_work() {
    let mut pair = triangle_pair();
    let options = free_molecule();
    let mesh = options.mesh(9).unwrap();
    let mut z = mesh
        .seed(&triangle_seed(), pair.period, options.min_split)
        .unwrap();
    for (i, value) in z.iter_mut().enumerate() {
        *value += 0.05 * (1.7 * i as f64).sin();
    }
    let basis = mesh.rigid_basis(&z, &pair.masses).unwrap();
    assert_eq!(basis.ncols(), 6);
    for (i, column) in basis.columns().into_iter().enumerate() {
        for (j, other) in basis.columns().into_iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close("orthonormal", column.dot(&other), expected, 1e-13);
        }
    }
    let mut action = LobattoAction {
        pair: &mut pair,
        mesh: &mesh,
        free_cartesian: true,
        curvature: Curvature::Surface,
        calls: SurfaceCalls::default(),
    };
    let samples = action.sample(&z).unwrap();
    let gradient = action.gradient(&z, &samples).gradient;
    let force = ndarray::ArrayView1::from(&gradient[..mesh.layout.n_coord]);
    assert!(force.dot(&force).sqrt() > 0.1);
    for column in basis.columns() {
        assert_close("work of a rigid motion", column.dot(&force), 0.0, 1e-12);
    }
}

/// `surface` with a constant force on every coordinate.
fn with_push(mut surface: impl Pes, push: [f64; 9]) -> impl Pes {
    CallbackPes::new(move |xs: &[f64], n: usize, d: usize, deriv: u8| {
        let mut values = surface.evaluate(xs, n, d, deriv);
        for (energy, x) in values.energy.iter_mut().zip(xs.chunks_exact(d)) {
            *energy += exact_dot_f64(x, &push);
        }
        for row in values
            .gradient
            .iter_mut()
            .flat_map(|g| g.chunks_exact_mut(d))
        {
            row.iter_mut().zip(push).for_each(|(g, f)| *g += f);
        }
        values
    })
}

fn pushed_triangle_pair([reactant, product]: [[f64; 9]; 2]) -> DiabaticPair<impl Pes, impl Pes> {
    let pair = triangle_pair();
    let (reactant, product) = (
        with_push(pair.reactant, reactant),
        with_push(pair.product, product),
    );
    DiabaticPair::new(reactant, product, 0.02, 1.0, pair.masses, 4.0).unwrap()
}

/// The surfaces were refused because they hold the molecule.
fn assert_not_free<T: std::fmt::Debug>(what: &str, refused: Result<T, SiError>) {
    let Err(SiError::Value(text)) = &refused else {
        panic!("{what}: {refused:?}");
    };
    assert!(
        text.contains("no net force and no torque"),
        "{what}: {text}"
    );
}

#[test]
fn surfaces_that_push_a_free_molecule_are_refused() {
    let (seed, options) = (triangle_seed(), free_molecule());
    let none = [0.0; 9];
    let one_atom = [0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0];
    // An acceleration of all atoms, and its opposite. The latter two add up to almost
    // nothing along the path.
    let field = |a: f64| [12.0 * a, 0.0, 0.0, a, 0.0, 0.0, 16.0 * a, 0.0, 0.0];
    // No net force, and a torque about an axis in the plane of the atoms.
    let torque = [0.0, 0.0, 0.3, 0.0, 0.0, -0.3, 0.0, 0.0, 0.0];
    for (what, pushes) in [
        ("one atom", [one_atom; 2]),
        ("a field", [field(0.05); 2]),
        ("opposite fields", [field(0.05), field(-0.05)]),
        ("a torque", [torque; 2]),
        ("a torque on the product", [none, torque]),
    ] {
        let pair = || pushed_triangle_pair(pushes);
        assert_not_free(
            what,
            lobatto_golden_rule_orbit(&mut pair(), &seed, &options),
        );
        assert_not_free(
            what,
            rpi_golden_rule_rate(&mut pair(), &seed, [16; 2], &options),
        );
    }

    // A small one is reported. All of the field is rigid, and the heaviest atom has the
    // largest part.
    for (acceleration, tolerance) in [(0.0, 1e-13), (1e-4, 1e-9)] {
        let mut pair = pushed_triangle_pair([field(acceleration); 2]);
        let orbit = lobatto_golden_rule_orbit(&mut pair, &seed, &options).unwrap();
        let expected = 16.0 * acceleration / orbit.steepest();
        assert_close(
            "rigid part",
            orbit.rigid_force().unwrap(),
            expected,
            tolerance,
        );
    }
}

#[test]
fn a_trapped_path_is_no_path_of_a_free_molecule() {
    let places = [0.0, 0.3, 1.1, -0.4, 0.2, 0.7, 1.3, -0.9];
    let wells = places
        .iter()
        .fold(Wells::new(1.0, 0.5, 4.0), |wells, &place| {
            wells.with_mode([1.5; 2], [place; 2])
        });
    let seed = wells.seed(&wells.exact(), 0.1);
    let options = LobattoGoldenOptions::default();
    let own = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options).unwrap();
    assert_eq!(own.orbit.rigid_force(), None);
    let free = LobattoGoldenOptions {
        free_cartesian: true,
        ..options
    };
    let mut pair = wells.pair();
    let (orbit, surfaces) = (&own.orbit, Curvature::Surface);
    let prefactor = lobatto_golden_rule_prefactor(&mut pair, orbit, &seed, &free, surfaces);
    assert_not_free("the prefactor", prefactor);
    let refinement = PathCurvatureOptions::default();
    let sampled = lobatto_golden_rule_path_rate(
        &mut pair,
        orbit,
        &seed,
        &free,
        &refinement,
        &mut true_hessians,
    );
    assert_not_free("the path rate", sampled);
    let passes = LobattoSurrogateOptions {
        base: free,
        ..Default::default()
    };
    let beside = lobatto_golden_rule_broken_orbit(&mut pair, orbit, &passes, 4, &mut true_hessians);
    assert_not_free("the path beside it", beside);
}

/// Crossing point at `hop` with the values of both surfaces there.
fn crossing_at<'a>(hop: &'a [f64], values: &'a [PesDeriv; 2]) -> CrossingPoint<'a> {
    CrossingPoint {
        coordinates: hop,
        energy: 0.1,
        gradients: values.each_ref().map(|at| at.gradient.as_deref().unwrap()),
        hessians: values.each_ref().map(|at| at.hessian.as_deref().unwrap()),
        coupling: 0.02,
    }
}

#[test]
fn a_crossing_point_of_a_free_molecule_has_no_net_force() {
    let seed = triangle_seed();
    let minimum = triangle_pair().reactant.evaluate(&seed.reactant, 1, 9, 2);
    let reactant = ReactantWell {
        coordinates: &seed.reactant,
        energy: 0.0,
        hessian: minimum.hessian.as_deref().unwrap(),
        spin_degeneracy: 1.0,
    };
    let (none, push) = ([0.0; 9], [0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0]);
    for (pushes, reason) in [
        // The hop is not the minimum of the seam, which is checked after the forces.
        ([none; 2], "above the minimum of the seam"),
        ([push; 2], "no net force and no torque"),
        ([none, push], "no net force and no torque"),
    ] {
        let mut pair = pushed_triangle_pair(pushes);
        let at_hop = [0, 1].map(|s| surface(&mut pair, s).evaluate(&seed.hop, 1, 9, 2));
        let crossing = crossing_at(&seed.hop, &at_hop);
        let refused = na_tst_and_wc_rate(&crossing, &reactant, &pair.masses, 4.0, 1.0, true);
        let text = refused.unwrap_err().to_string();
        assert!(text.contains(reason), "{text}");
    }
}

#[test]
fn linear_and_bent_geometries_are_not_combined() {
    let expect = |refused: SiError, reason: &str| {
        let text = refused.to_string();
        assert!(text.contains(reason), "{text}");
    };
    let linear = vec![0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 3.0, 0.0, 0.0];
    let hessian: Vec<f64> = (0..81)
        .map(|k| if k % 10 == 0 { 1.0 } else { 0.0 })
        .collect();

    // A linear minimum. It belongs to another surface, so the one of the pair is not asked.
    let seed = LobattoGoldenSeed {
        reactant: linear.clone(),
        reactant_energy_override: Some(0.0),
        ..triangle_seed()
    };
    let options = LobattoGoldenOptions {
        reactant_hessian_override: Some(hessian.clone()),
        reactant_check: ReactantCheck::OtherSurface,
        ..free_molecule()
    };
    let panels = lobatto_golden_rule_rate(&mut triangle_pair(), &seed, &options);
    expect(panels.unwrap_err(), "different rigid motions");
    let ring = rpi_golden_rule_rate(&mut triangle_pair(), &seed, [8; 2], &options);
    expect(ring.unwrap_err(), "different rigid motions");
    let mut pair = triangle_pair();
    let at_hop = [0, 1].map(|s| surface(&mut pair, s).evaluate(&seed.hop, 1, 9, 2));
    let reactant = ReactantWell {
        coordinates: &linear,
        energy: 0.0,
        hessian: &hessian,
        spin_degeneracy: 1.0,
    };
    let crossing = crossing_at(&seed.hop, &at_hop);
    let classical = na_tst_and_wc_rate(&crossing, &reactant, &pair.masses, 4.0, 1.0, true);
    expect(classical.unwrap_err(), "different rigid motions");

    // A linear turning point.
    let start = LobattoGoldenSeed {
        turning_reactant: Some(linear.clone()),
        ..triangle_seed()
    };
    let path = lobatto_golden_rule_orbit(&mut triangle_pair(), &start, &free_molecule());
    expect(path.unwrap_err(), "share one rigid symmetry");
}

#[test]
fn errors_of_the_energies_add_up_in_the_action() {
    let mut pair = triangle_pair();
    let options = LobattoGoldenOptions {
        elements_product: 3,
        ..free_molecule()
    };
    let orbit = lobatto_golden_rule_orbit(&mut pair, &triangle_seed(), &options).unwrap();
    let action = LobattoAction {
        pair: &mut pair,
        mesh: &orbit.mesh,
        free_cartesian: true,
        curvature: Curvature::Surface,
        calls: SurfaceCalls::default(),
    };
    let error = 1e-3;
    let mut squares = 0.0;
    for alpha in 0..2 {
        for node in 0..orbit.samples[alpha].energy.len() {
            let mut samples = orbit.samples.clone();
            samples[alpha].energy[node] += error;
            let changed = action.gradient(&orbit.dofs, &samples).action;
            squares += (changed - orbit.action).powi(2);
        }
    }
    let expected = orbit.action_error(error);
    assert_close("error of the action", squares.sqrt(), expected, 1e-11);
}

#[test]
fn the_determinant_is_scaled_where_the_plain_product_underflows() {
    let rows = dtn_scaling_stability_probe(&[10.0, 100.0, 1000.0, 5000.0], 8).unwrap();
    for row in &rows {
        assert!(row.scaled_rel_err < 1e-12, "{row:?}");
    }
    // exp(-2500) is below the smallest number.
    assert!(rows[3].raw_log_prefactor.is_none());
}

#[test]
fn degeneracy_and_coupling_are_factors_of_the_rate() {
    let wells = Wells::new(1.0, 0.5, 4.0);
    let exact = wells.exact();
    let seed = wells.seed(&exact, 0.1);
    let triplet = LobattoGoldenOptions {
        spin_degeneracy_reactant: 3.0,
        ..Default::default()
    };
    let mut pair = wells
        .pair()
        .with_coupling_field(|hop| Ok(0.05 * (1.0 + 0.4 * hop[0])));
    let got = lobatto_golden_rule_rate(&mut pair, &seed, &triplet).unwrap();
    let factor = (1.0 + 0.4 * exact.hop[0]).powi(2) / 3.0;
    assert_close("ln k", got.log_rate, exact.log_rate + factor.ln(), 1e-11);
}

#[test]
fn the_crossing_point_gives_the_classical_and_weak_coupling_rates() {
    let mut wells = Wells::new(1.0, 0.5, 0.05).with_mode([3.0; 2], [0.0; 2]);
    wells.angle = 0.6;
    let hop = wells.turn(&[-0.25, 0.0], -wells.angle);
    let mut pair = wells.pair();
    let at_hop = [0, 1].map(|s| surface(&mut pair, s).evaluate(&hop, 1, 2, 2));
    let [reactant, product] = &at_hop;
    assert_close(
        "the surfaces cross",
        reactant.energy[0],
        product.energy[0],
        1e-14,
    );
    let crossing = CrossingPoint {
        coordinates: &hop,
        energy: reactant.energy[0],
        gradients: [
            reactant.gradient.as_deref().unwrap(),
            product.gradient.as_deref().unwrap(),
        ],
        hessians: [
            reactant.hessian.as_deref().unwrap(),
            product.hessian.as_deref().unwrap(),
        ],
        coupling: wells.delta,
    };
    let minimum = wells.turn(&wells.centre[0], -wells.angle);
    let well = ReactantWell {
        coordinates: &minimum,
        energy: 0.0,
        hessian: reactant.hessian.as_deref().unwrap(),
        spin_degeneracy: 1.0,
    };
    let rates =
        na_tst_and_wc_rate(&crossing, &well, &wells.masses, wells.beta, 1.0, false).unwrap();
    // The slopes are 0.75 and -1.25 along the mode that crosses.
    assert_close("slope difference", rates.delta_grad_mw, 2.0, 1e-13);
    assert_close("seam frequency", rates.seam_frequencies[0], 3.0, 1e-12);
    let onset = wells.beta.powi(3) / 24.0 * (0.75_f64 * 1.25 / 2.0).powi(2);
    assert_close("tunnelling factor", rates.kappa_wc.ln(), onset, 1e-15);
    // The exact rate leaves the classical one at second order in beta, with the
    // tunnelling factor as the next term.
    let gap = |beta: f64| {
        let mut hotter = wells.clone();
        hotter.beta = beta;
        let classical =
            na_tst_and_wc_rate(&crossing, &well, &wells.masses, beta, 1.0, false).unwrap();
        hotter.exact().log_rate - classical.log_na_tst_rate
    };
    let gaps = [gap(0.02), gap(0.01)];
    assert!(gaps[0].abs() < 2e-4, "{gaps:?}");
    assert_close("order of the correction", gaps[0] / gaps[1], 4.0, 0.05);
}

#[test]
fn a_crossing_point_beside_the_minimum_of_the_seam_is_refused() {
    // The seam runs along the second mode through the hop at -0.25.
    let (stiffness, beta) = (9.0, 2.0);
    let mut wells = Wells::new(1.0, 0.5, beta).with_mode([3.0; 2], [0.0; 2]);
    wells.angle = 0.6;
    let mut pair = wells.pair();
    let minimum = wells.turn(&wells.centre[0], -wells.angle);
    let mut rate = |along: f64| {
        let point = wells.turn(&[-0.25, along], -wells.angle);
        let [reactant, product] = [0, 1].map(|s| surface(&mut pair, s).evaluate(&point, 1, 2, 2));
        let [reactant_hessian, product_hessian] =
            [&reactant, &product].map(|at| at.hessian.as_deref().unwrap());
        let crossing = CrossingPoint {
            coordinates: &point,
            energy: reactant.energy[0],
            gradients: [&reactant, &product].map(|at| at.gradient.as_deref().unwrap()),
            hessians: [reactant_hessian, product_hessian],
            coupling: wells.delta,
        };
        let well = ReactantWell {
            coordinates: &minimum,
            energy: 0.0,
            hessian: reactant_hessian,
            spin_degeneracy: 1.0,
        };
        na_tst_and_wc_rate(&crossing, &well, &wells.masses, beta, 1.0, false)
    };
    let height = |along: f64| 0.5 * beta * stiffness * along * along;
    let lowest = rate(0.0).unwrap();
    assert_close("height of the minimum", lowest.seam_offset, 0.0, 1e-28);
    let beside = rate(0.07).unwrap();
    assert_close("height", beside.seam_offset, height(0.07), 1e-14);
    assert_close(
        "ln k at the minimum",
        beside.log_na_tst_rate + beside.seam_offset,
        lowest.log_na_tst_rate,
        1e-13,
    );
    for along in [0.08, -0.5, 2.0] {
        let refused = rate(along);
        let Err(SiError::Value(text)) = &refused else {
            panic!("{refused:?}");
        };
        assert!(
            text.contains(&format!("{:.3e} k_B T", height(along))),
            "{text}"
        );
    }
}

/// A surface that learns. Its fit is wrong by a linear term, which shrinks with
/// every batch of true values and stays above `floor`.
struct Learner<S> {
    truth: S,
    phase: Phase,
    bias: f64,
    floor: f64,
    true_points: usize,
    fit_points: usize,
}

impl<S> Learner<S> {
    fn new(truth: S, floor: f64) -> Self {
        Self {
            truth,
            phase: Phase::Orbit,
            bias: 0.15,
            floor,
            true_points: 0,
            fit_points: 0,
        }
    }
}

impl<S: Pes> Pes for Learner<S> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut values = self.truth.evaluate(xs, n_geom, n_dof, deriv);
        if self.phase != Phase::Surrogate {
            self.true_points += n_geom;
            self.bias = (0.2 * self.bias).max(self.floor);
            return values;
        }
        self.fit_points += n_geom;
        for (energy, x) in values.energy.iter_mut().zip(xs.chunks_exact(n_dof)) {
            *energy += self.bias * x[0];
        }
        for gradient in values
            .gradient
            .iter_mut()
            .flat_map(|g| g.chunks_exact_mut(n_dof))
        {
            gradient[0] += self.bias;
        }
        values
    }

    fn curvature_without_surface_calls(&self) -> bool {
        self.phase == Phase::Surrogate
    }

    fn values_without_surface_calls(&self) -> bool {
        self.phase == Phase::Surrogate
    }

    fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
    }
}

/// Hessians of the surfaces themselves.
fn true_hessians<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    points: &[PathPoint],
) -> Result<Vec<CurvatureSample>, SiError> {
    points
        .iter()
        .map(|point| {
            let (x, mut calls) = (&point.coordinates, SurfaceCalls::default());
            let (_, gradient, hessian) =
                surface_hessians(surface(pair, point.surface), x, x.len(), &mut calls)?;
            Ok(CurvatureSample {
                gradient,
                hessian: hessian.concat(),
            })
        })
        .collect()
}

#[test]
fn passes_on_a_learning_fit_reach_the_true_path() {
    let wells = Wells::new(1.0, 0.5, 4.0);
    let exact = wells.exact();
    let mut pair = wells.pair_of(
        Learner::new(wells.surface(0), 0.0),
        Learner::new(wells.surface(1), 0.0),
    );
    let seed = LobattoGoldenSeed {
        reactant_energy_override: Some(0.0),
        ..wells.seed(&exact, 0.25)
    };
    let options = LobattoSurrogateOptions {
        base: LobattoGoldenOptions {
            newton_tolerance: 1e-10,
            reactant_hessian_override: Some(vec![1.0]),
            ..Default::default()
        },
        max_surrogate_passes: 16,
        surrogate_tolerance: 1e-12,
        direct_iterations: 0,
        ..Default::default()
    };
    let got = lobatto_golden_rule_surrogate_rate(&mut pair, &seed, &options).unwrap();
    assert_close("ln k", got.log_rate, exact.log_rate, 1e-9);
    assert_close("action", got.orbit.action(), exact.action, 1e-11);
    // Only the points of a path and the reactant reach the true surfaces.
    let batch = 2 * 2 * (8 + 1 + 3);
    let expected = SurfaceCalls {
        gradients: batch * (got.orbit.iterations() + 1) + 1,
        hessians: 0,
    };
    assert_eq!(got.calls, expected);
    assert_eq!(
        pair.reactant.true_points + pair.product.true_points,
        expected.gradients
    );
    assert!(pair.reactant.fit_points > 0 && pair.product.fit_points > 0);
}

/// With the residuals of passes on fits of density-functional surfaces.
#[test]
fn passes_end_when_the_residual_does_not_fall() {
    let made = |residuals: &[f64]| {
        let mut stall = Stall::new(0.85, f64::INFINITY);
        let end = residuals.iter().position(|&residual| {
            stall.record(residual);
            stall.passes == 3
        });
        end.map(|index| index + 1)
    };
    // The first path is close by chance. The second one is not, and from there the
    // residual falls.
    assert_eq!(made(&[0.9725, 11.52, 2.698, 1.605]), None);
    // The residual stays where it is.
    let level = [
        0.5198, 0.1129, 0.03332, 0.02275, 0.01768, 0.01653, 0.01669, 0.0168,
    ];
    assert_eq!(made(&level), Some(8));
    // It goes up and down.
    let waves = [
        6.466, 5.964, 4.585, 1.644, 1.243, 1.372, 2.638, 1.056, 1.105, 1.456, 1.53,
    ];
    assert_eq!(made(&waves), Some(11));
}

/// `S = c^2 / 2 - (tau - 1/2)^2 / 2`, with 2.2 times the curvature along `c` in the
/// Hessian. A short step then lowers the gradient by 1 / 2.2 of what the Hessian
/// predicts, and a step to the zero of the linear model by 0.7 of it.
struct TooStiff {
    gradients: usize,
}

impl DiscreteAction for TooStiff {
    type Samples = ();

    fn period(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn sample(&mut self, _: &[f64]) -> Result<(), SiError> {
        self.gradients += 1;
        Ok(())
    }

    fn gradient(&self, z: &[f64], (): &()) -> ActionGradient {
        ActionGradient {
            action: 0.5 * (z[0].powi(2) - (z[1] - 0.5).powi(2)),
            gradient: vec![z[0], 0.5 - z[1]],
            tau_magnitude: 0.5,
        }
    }

    fn hessian(&mut self, _: &[f64], (): &()) -> Result<PathHessian, SiError> {
        Ok(Array2::from_diag(&arr1(&[2.2, -1.0])).into())
    }

    fn rigid_basis(&self, _: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        Ok(None)
    }
}

/// The path starts 75 trust radii away. With a radius that keeps its size, it needs
/// as many steps to come near.
#[test]
fn the_radius_grows_with_a_hessian_that_is_not_exact() {
    let mut action = TooStiff { gradients: 0 };
    let mut z = [300.0, 0.5];
    let options = NewtonOptions {
        tolerance: 1e-2,
        max_iterations: 200,
        min_split: 1e-4,
        whole_steps: false,
        trace: None,
    };
    let path = find_stationary_path(&mut action, &mut z, None, &options).unwrap();
    assert!(path.converged(), "residual {}", path.residual);
    assert!(action.gradients <= 25, "{} gradients", action.gradients);
}

/// A bond of length one with a weak force that turns it onto the axis `y`, and one coordinate
/// that nothing depends on:
/// `S = STIFF (x^2 + y^2 - 1)^2 / 8 - y - (tau - 1/2)^2 / 2`.
struct Bond {
    gradients: usize,
    exact: bool,
}

impl Bond {
    const STIFF: f64 = 300.0;
}

impl DiscreteAction for Bond {
    type Samples = ();

    fn period(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn sample(&mut self, _: &[f64]) -> Result<(), SiError> {
        self.gradients += 1;
        Ok(())
    }

    fn gradient(&self, z: &[f64], (): &()) -> ActionGradient {
        let [x, y, _, tau] = z.try_into().unwrap();
        let off = x * x + y * y - 1.0;
        let pull = 0.5 * Self::STIFF * off;
        ActionGradient {
            action: 0.125 * Self::STIFF * off * off - y - 0.5 * (tau - 0.5).powi(2),
            gradient: vec![pull * x, pull * y - 1.0, 0.0, 0.5 - tau],
            tau_magnitude: 0.5,
        }
    }

    fn hessian(&mut self, z: &[f64], (): &()) -> Result<PathHessian, SiError> {
        let (x, y) = (z[0], z[1]);
        let pull = 0.5 * Self::STIFF * (x * x + y * y - 1.0);
        let cross = Self::STIFF * x * y;
        let mut hessian = Array2::from_diag(&arr1(&[
            pull + Self::STIFF * x * x,
            pull + Self::STIFF * y * y,
            0.0,
            -1.0,
        ]));
        hessian[[0, 1]] = cross;
        hessian[[1, 0]] = cross;
        Ok(hessian.into())
    }

    fn rigid_basis(&self, _: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        Ok(Some(arr2(&[[0.0], [0.0], [1.0]])))
    }

    fn has_exact_hessian(&self) -> bool {
        self.exact
    }
}

/// Every straight step makes the bond longer, and the gradient larger.
#[test]
fn a_molecule_turns_in_whole_steps_with_exact_hessians() {
    let turned = |exact: bool| {
        let mut action = Bond {
            gradients: 0,
            exact,
        };
        // The bond is as long as the force makes it in this direction.
        let (sine, cosine) = 1.0_f64.sin_cos();
        let length = (1.0 + 2.0 * sine / Bond::STIFF).sqrt();
        let mut z = [length * cosine, length * sine, 0.3, 0.4];
        let options = NewtonOptions {
            tolerance: 1e-9,
            max_iterations: 1000,
            min_split: 1e-4,
            whole_steps: true,
            trace: None,
        };
        let path = find_stationary_path(&mut action, &mut z, None, &options).unwrap();
        assert!(path.converged(), "residual {}", path.residual);
        assert!(z[0].abs() < 1e-8, "{z:?}");
        assert!((z[1] - 1.0 - 1.0 / Bond::STIFF).abs() < 1e-4, "{z:?}");
        assert_eq!(z[2], 0.3);
        action.gradients
    };
    let (exact, model) = (turned(true), turned(false));
    assert!(exact <= 25, "{exact} gradients");
    assert!(model > 2 * exact, "{model} gradients, and {exact}");
}

/// The predissociation with this error in each gradient, another one at each geometry.
fn noisy_orbit(noise: f64, goal: Option<f64>) -> LobattoGoldenOrbit {
    let [well, wall] = predissociation(0.0).map(|truth| {
        surface_from(move |x| {
            let (energy, mut gradient, hessian) = truth(x);
            gradient[0] += noise * (1e9 * x[0]).sin();
            (energy, gradient, hessian)
        })
    });
    let mut pair = DiabaticPair::new(well, wall, 0.01, 1.0, vec![1.0], 3.0).unwrap();
    let options = LobattoGoldenOptions {
        newton_tolerance: 1e-2,
        newton_goal: goal,
        ..Default::default()
    };
    lobatto_golden_rule_orbit(&mut pair, &predissociation_seed(2.3, 1.2), &options).unwrap()
}

#[test]
fn a_path_goes_on_to_its_goal() {
    let [accepted, tight] = [None, Some(1e-10)].map(|goal| noisy_orbit(0.0, goal));
    assert!(accepted.residual() > 1e-10 && accepted.residual() <= 1e-2);
    assert!(tight.residual() <= 1e-10, "{:e}", tight.residual());
    assert_eq!(tight.tolerance(), accepted.tolerance());
    assert!(tight.iterations > accepted.iterations);
}

/// The noise is far above the goal, so the path cannot reach it.
#[test]
fn noise_ends_the_way_to_the_goal() {
    for noise in [1e-7, 1e-5, 1e-3] {
        let [accepted, tight] = [None, Some(1e-12)].map(|goal| noisy_orbit(noise, goal));
        assert!(tight.residual() > 1e-12, "{noise}");
        assert!(tight.residual() <= accepted.residual(), "{noise}");
        assert!(tight.residual() < 10.0 * noise, "{noise}");
        let more = tight.calls.gradients - accepted.calls.gradients;
        assert!(
            more <= 6 * accepted.calls.gradients / accepted.iterations,
            "{noise}: {more}"
        );
    }
}

/// `S = c^2 / 2 - (tau - 1/2)^2 / 2` on a surface that has no value anywhere else.
struct Lost;

impl DiscreteAction for Lost {
    type Samples = ();

    fn period(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn sample(&mut self, _: &[f64]) -> Result<(), SiError> {
        Err(SiError::runtime("the engine gave no forces"))
    }

    fn gradient(&self, z: &[f64], (): &()) -> ActionGradient {
        ActionGradient {
            action: 0.5 * (z[0].powi(2) - (z[1] - 0.5).powi(2)),
            gradient: vec![z[0], 0.5 - z[1]],
            tau_magnitude: 0.5,
        }
    }

    fn hessian(&mut self, _: &[f64], (): &()) -> Result<PathHessian, SiError> {
        Ok(PathHessian::Whole(Array2::from_diag(&arr1(&[1.0, -1.0]))))
    }

    fn rigid_basis(&self, _: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        Ok(None)
    }
}

#[test]
fn a_failed_step_to_the_goal_leaves_the_path() {
    let mut z = [1e-3, 0.5];
    let options = NewtonOptions {
        tolerance: 1e-2,
        max_iterations: 10,
        min_split: 1e-4,
        whole_steps: false,
        trace: None,
    };
    let path = find_stationary_path(&mut Lost, &mut z, Some(()), &options).unwrap();
    let path = improve(&mut Lost, &mut z, path, 1e-6, options.min_split);
    assert!(path.converged());
    assert_eq!((path.residual, z), (1e-3, [1e-3, 0.5]));
}

/// A bond of length one with a weak force that turns it onto the axis `y`, and one coordinate
/// that nothing depends on:
/// `S = STIFF (x^2 + y^2 - 1)^2 / 8 - y - (tau - 1/2)^2 / 2`.
struct Bond {
    gradients: usize,
    exact: bool,
}

impl Bond {
    const STIFF: f64 = 300.0;
}

impl DiscreteAction for Bond {
    type Samples = ();

    fn period(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn sample(&mut self, _: &[f64]) -> Result<(), SiError> {
        self.gradients += 1;
        Ok(())
    }

    fn gradient(&self, z: &[f64], (): &()) -> ActionGradient {
        let [x, y, _, tau] = z.try_into().unwrap();
        let off = x * x + y * y - 1.0;
        let pull = 0.5 * Self::STIFF * off;
        ActionGradient {
            action: 0.125 * Self::STIFF * off * off - y - 0.5 * (tau - 0.5).powi(2),
            gradient: vec![pull * x, pull * y - 1.0, 0.0, 0.5 - tau],
            tau_magnitude: 0.5,
        }
    }

    fn hessian(&mut self, z: &[f64], (): &()) -> Result<PathHessian, SiError> {
        let (x, y) = (z[0], z[1]);
        let pull = 0.5 * Self::STIFF * (x * x + y * y - 1.0);
        let cross = Self::STIFF * x * y;
        let mut hessian = Array2::from_diag(&arr1(&[
            pull + Self::STIFF * x * x,
            pull + Self::STIFF * y * y,
            0.0,
            -1.0,
        ]));
        hessian[[0, 1]] = cross;
        hessian[[1, 0]] = cross;
        Ok(hessian.into())
    }

    fn rigid_basis(&self, _: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        Ok(Some(arr2(&[[0.0], [0.0], [1.0]])))
    }

    fn has_exact_hessian(&self) -> bool {
        self.exact
    }
}

/// Every straight step makes the bond longer, and the gradient larger.
#[test]
fn a_molecule_turns_in_whole_steps_with_exact_hessians() {
    let turned = |exact: bool| {
        let mut action = Bond {
            gradients: 0,
            exact,
        };
        // The bond is as long as the force makes it in this direction.
        let (sine, cosine) = 1.0_f64.sin_cos();
        let length = (1.0 + 2.0 * sine / Bond::STIFF).sqrt();
        let mut z = [length * cosine, length * sine, 0.3, 0.4];
        let options = NewtonOptions {
            tolerance: 1e-9,
            max_iterations: 1000,
            min_split: 1e-4,
            whole_steps: true,
            trace: None,
        };
        let path = find_stationary_path(&mut action, &mut z, None, &options).unwrap();
        assert!(path.converged(), "residual {}", path.residual);
        assert!(z[0].abs() < 1e-8, "{z:?}");
        assert!((z[1] - 1.0 - 1.0 / Bond::STIFF).abs() < 1e-4, "{z:?}");
        assert_eq!(z[2], 0.3);
        action.gradients
    };
    let (exact, model) = (turned(true), turned(false));
    assert!(exact <= 25, "{exact} gradients");
    assert!(model > 2 * exact, "{model} gradients, and {exact}");
}

#[test]
fn true_gradients_finish_a_path_where_the_fit_stalls() {
    let seed = predissociation_seed(2.3, 1.2);
    let learners = || {
        let [well, wall] = predissociation(0.0)
            .map(surface_from)
            .map(|truth| Learner::new(truth, 0.02));
        DiabaticPair::new(well, wall, 0.01, 1.0, vec![1.0], 3.0).unwrap()
    };
    let stalled = LobattoSurrogateOptions {
        direct_iterations: 0,
        ..Default::default()
    };
    let refused = lobatto_golden_rule_surrogate_orbit(&mut learners(), &seed, &stalled, None);
    assert!(
        matches!(
            refused,
            Err(SiError::Golden(
                GoldenRefusal::HoppingPoint { .. } | GoldenRefusal::StationaryTau { .. }
            ))
        ),
        "{refused:?}"
    );

    let base = LobattoGoldenOptions::default();
    let direct = lobatto_golden_rule_orbit(&mut learners(), &seed, &base).unwrap();
    let finished = |options: &LobattoSurrogateOptions, asked: usize| {
        let mut pair = learners();
        let mut count = 0;
        let mut hessians = |pair: &mut DiabaticPair<_, _>, points: &[PathPoint]| {
            count += points.len();
            true_hessians(pair, points)
        };
        let orbit =
            lobatto_golden_rule_surrogate_orbit(&mut pair, &seed, options, Some(&mut hessians))
                .unwrap();
        assert!(orbit.residual() <= orbit.tolerance());
        assert!(
            orbit.direct_iterations() > 0,
            "{} passes",
            orbit.iterations()
        );
        assert_eq!((count, orbit.calls().hessians), (asked, asked));
        assert_close("action", orbit.action(), direct.action(), 1e-12);
        let refinement = PathCurvatureOptions::default();
        lobatto_golden_rule_path_rate(
            &mut pair,
            &orbit,
            &seed,
            &options.base,
            &refinement,
            &mut true_hessians,
        )
        .unwrap()
    };
    // Six Hessians along the path for the Newton matrix, or those of a
    // neighbouring path.
    let first = finished(&LobattoSurrogateOptions::default(), 6);
    let from_neighbour = LobattoSurrogateOptions {
        initial_curvature: Some(first.curvature.clone()),
        ..Default::default()
    };
    let second = finished(&from_neighbour, 0);
    assert_close("ln k", second.rate.log_rate, first.rate.log_rate, 1e-10);
}

/// The last two orders of a rate agree, and the last one is at least four. Their
/// difference is a part of the error of the rate from its Hessians.
fn assert_agreement(sampled: &PathCurvatureRate, refinement: &PathCurvatureOptions) {
    let [.., coarse, fine] = &sampled.levels[..] else {
        panic!("a single order: {:?}", sampled.levels);
    };
    let change = (fine.log_rate.unwrap() - coarse.log_rate.unwrap()).abs();
    assert!(
        fine.order >= 4 && change <= refinement.tolerance,
        "{:?}",
        sampled.levels
    );
    let of_hessians = sampled.rate.error.hessians.unwrap();
    assert!(of_hessians >= change && of_hessians <= sampled.rate.error.total().unwrap());
}

#[test]
fn a_few_hessians_along_the_path_give_the_rate() {
    let (seed, options) = (triangle_seed(), free_molecule());
    let mut pair = triangle_pair();
    let exact = lobatto_golden_rule_rate(&mut pair, &seed, &options).unwrap();
    let mut asked = 0;
    let mut hessians = |pair: &mut DiabaticPair<_, _>, points: &[PathPoint]| {
        asked += points.len();
        true_hessians(pair, points)
    };
    let refinement = PathCurvatureOptions {
        max_order: 16,
        tolerance: 1e-7,
        ..Default::default()
    };
    let sampled = lobatto_golden_rule_path_rate(
        &mut pair,
        &exact.orbit,
        &seed,
        &options,
        &refinement,
        &mut hessians,
    )
    .unwrap();
    assert_agreement(&sampled, &refinement);
    let last = sampled.levels.last().unwrap();
    assert_eq!(asked, last.hessians, "nested points are asked for once");
    assert_eq!(last.hessians, 2 * (last.order + 1));
    let gaps: Vec<f64> = sampled
        .levels
        .iter()
        .map(|level| (level.log_rate.unwrap() - exact.log_rate).abs())
        .collect();
    assert!(
        gaps.windows(2).all(|pair| pair[1] < 0.2 * pair[0]),
        "{gaps:?}"
    );
    assert!(gaps[gaps.len() - 1] < refinement.tolerance, "{gaps:?}");
    assert!(sampled.levels.iter().all(|level| level.gradient_gap < 1e-9));
}

/// A surface that learns energies and gradients, as `GpCurvaturePes` does. It
/// answers a true Hessian in [`Phase::Saddle`] only. The one of its fit belongs
/// to another surface.
struct FittedHessian<S, F> {
    truth: S,
    fit: F,
    phase: Phase,
    /// Points with a gradient and no Hessian in [`Phase::Saddle`].
    saddle_gradients: usize,
}

impl<S, F> FittedHessian<S, F> {
    fn new(truth: S, fit: F) -> Self {
        Self {
            truth,
            fit,
            phase: Phase::Saddle,
            saddle_gradients: 0,
        }
    }
}

impl<S: Pes, F: Pes> Pes for FittedHessian<S, F> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut values = self.truth.evaluate(xs, n_geom, n_dof, deriv);
        if self.phase != Phase::Saddle {
            values.hessian = self.fit.evaluate(xs, n_geom, n_dof, deriv).hessian;
        } else if deriv == 1 {
            self.saddle_gradients += n_geom;
        }
        values
    }

    fn curvature_without_surface_calls(&self) -> bool {
        self.phase != Phase::Saddle
    }

    fn values_without_surface_calls(&self) -> bool {
        self.phase == Phase::Surrogate
    }

    fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
    }
}

impl Wells {
    /// The same wells with all curvatures `factor` times as large.
    fn stiffer(mut self, factor: f64) -> Self {
        for omega in self.omega.iter_mut().flatten() {
            *omega *= factor.sqrt();
        }
        self
    }

    /// Both surfaces learn, and the curvature of their fit is the one of `fit`.
    fn fitted_pair(&self, fit: &Self) -> DiabaticPair<impl Pes, impl Pes> {
        let [reactant, product] =
            [0, 1].map(|s| FittedHessian::new(self.surface(s), fit.surface(s)));
        self.pair_of(reactant, product)
    }
}

/// Where a [`Counting`] surface takes its Hessians from.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Answer {
    /// The surface in every phase, in a batch.
    Batch,
    /// The surface in every phase, by products along the coordinates.
    Products,
    /// As `GpCurvaturePes`: the surface in [`Phase::Saddle`], otherwise a fit. In
    /// [`Phase::Surrogate`] the energies and gradients are those of the fit too.
    Learning,
}

/// A surface that counts what it is asked for.
struct Counting<S> {
    truth: S,
    answer: Answer,
    phase: Phase,
    calls: SurfaceCalls,
    products: usize,
}

impl<S> Counting<S> {
    fn new(truth: S, answer: Answer, phase: Phase) -> Self {
        Self {
            truth,
            answer,
            phase,
            calls: SurfaceCalls::default(),
            products: 0,
        }
    }
}

impl<S: Pes> Pes for Counting<S> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        match (self.answer, self.phase) {
            (Answer::Learning, Phase::Surrogate) => {}
            (Answer::Learning, Phase::Orbit) => self.calls.gradients += n_geom,
            _ if deriv < 2 => self.calls.gradients += n_geom,
            _ => self.calls.hessians += n_geom,
        }
        let mut values = self.truth.evaluate(xs, n_geom, n_dof, deriv);
        if self.answer == Answer::Products {
            values.hessian = None;
        }
        values
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        self.products += 1;
        let hessian = self.truth.evaluate(x, 1, x.len(), 2).hessian.unwrap();
        let product = hessian
            .chunks_exact(x.len())
            .map(|row| exact_dot_f64(row, v))
            .collect();
        Ok(DirectionalProduct::quadratic(product, 0, 0.0))
    }

    fn curvature_without_surface_calls(&self) -> bool {
        self.answer == Answer::Learning && self.phase != Phase::Saddle
    }

    fn values_without_surface_calls(&self) -> bool {
        self.answer == Answer::Learning && self.phase == Phase::Surrogate
    }

    fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
    }
}

type CountedPair<S> = DiabaticPair<Counting<S>, Counting<S>>;

#[test]
fn every_route_reports_the_evaluations_of_its_surfaces() {
    let wells = Wells::new(1.0, 0.5, 4.0).with_mode([2.0; 2], [0.0; 2]);
    let exact = wells.exact();
    let seed = wells.seed(&exact, 0.1);
    let options = LobattoGoldenOptions::default();
    let refinement = PathCurvatureOptions::default();
    let sampled = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options)
        .and_then(|rate| {
            let (pair, orbit) = (&mut wells.pair(), &rate.orbit);
            lobatto_golden_rule_path_rate(
                pair,
                orbit,
                &seed,
                &options,
                &refinement,
                &mut true_hessians,
            )
        })
        .unwrap();
    // The reactant is evaluated once and not at every order.
    let hessians = sampled.rate.calls.hessians - sampled.rate.orbit.calls().hessians;
    assert_eq!(hessians, 1 + sampled.curvature.hessians());

    for (answer, phase) in [
        (Answer::Batch, Phase::Saddle),
        (Answer::Products, Phase::Saddle),
        (Answer::Learning, Phase::Saddle),
        (Answer::Learning, Phase::Orbit),
        (Answer::Learning, Phase::Surrogate),
    ] {
        let compare = |route: &str, run: &dyn Fn(&mut CountedPair<_>) -> SurfaceCalls| {
            let [reactant, product] =
                [0, 1].map(|s| Counting::new(wells.surface(s), answer, phase));
            let mut pair = wells.pair_of(reactant, product);
            let reported = run(&mut pair);
            let mut counted = pair.reactant.calls;
            counted += pair.product.calls;
            assert_eq!(reported, counted, "{route}, {answer:?} from {phase:?}");
            let products = pair.reactant.products + pair.product.products;
            let expected = if answer == Answer::Products {
                2 * counted.hessians
            } else {
                0
            };
            assert_eq!(products, expected, "{route}, {answer:?} from {phase:?}");
        };

        compare("path", &|pair| {
            let orbit = lobatto_golden_rule_orbit(pair, &seed, &options);
            orbit.unwrap().calls()
        });
        for (energy, hessian, dtn_max_phase) in [
            (None, None, options.dtn_max_phase),
            // The determinant has elements of its own.
            (None, None, 0.5),
            (Some(0.0), None, options.dtn_max_phase),
            (None, Some(vec![1.0, 0.0, 0.0, 4.0]), options.dtn_max_phase),
            (
                Some(0.0),
                Some(vec![1.0, 0.0, 0.0, 4.0]),
                options.dtn_max_phase,
            ),
        ] {
            let route = format!("rate with {energy:?}, {hessian:?} and phase {dtn_max_phase}");
            let seed = LobattoGoldenSeed {
                reactant_energy_override: energy,
                ..seed.clone()
            };
            let options = LobattoGoldenOptions {
                reactant_hessian_override: hessian,
                dtn_max_phase,
                ..options.clone()
            };
            compare(&route, &|pair| {
                let rate = lobatto_golden_rule_rate(pair, &seed, &options);
                rate.unwrap().calls
            });
        }
        for curvature in [
            Curvature::Surface,
            Curvature::Surrogate,
            Curvature::Path(&sampled.curvature),
        ] {
            compare("prefactor", &|pair| {
                let orbit = lobatto_golden_rule_orbit(pair, &seed, &options).unwrap();
                lobatto_golden_rule_prefactor(pair, &orbit, &seed, &options, curvature)
                    .unwrap()
                    .calls
            });
        }
        compare("path rate", &|pair| {
            let orbit = lobatto_golden_rule_orbit(pair, &seed, &options).unwrap();
            let hessians = &mut true_hessians;
            lobatto_golden_rule_path_rate(pair, &orbit, &seed, &options, &refinement, hessians)
                .unwrap()
                .rate
                .calls
        });

        let passes = LobattoSurrogateOptions::default();
        let no_pass = LobattoSurrogateOptions {
            max_surrogate_passes: 0,
            ..passes.clone()
        };
        let from_another_path = LobattoSurrogateOptions {
            initial_curvature: Some(sampled.curvature.clone()),
            ..no_pass.clone()
        };
        for (route, options, own_hessians) in [
            ("passes", &passes, false),
            ("iterations with Hessians of the fit", &no_pass, false),
            ("iterations with Hessians along the path", &no_pass, true),
            ("iterations with given Hessians", &from_another_path, false),
        ] {
            compare(route, &|pair| {
                let mut hessians = true_hessians;
                let hessians: Option<&mut PathHessians<'_, _, _>> = if own_hessians {
                    Some(&mut hessians)
                } else {
                    None
                };
                lobatto_golden_rule_surrogate_orbit(pair, &seed, options, hessians)
                    .unwrap()
                    .calls()
            });
        }
        compare("rate from the fit", &|pair| {
            let rate = lobatto_golden_rule_surrogate_rate(pair, &seed, &passes);
            rate.unwrap().calls
        });
        compare("ring polymer", &|pair| {
            let rate = rpi_golden_rule_rate(pair, &seed, [6, 8], &options);
            rate.unwrap().calls
        });
        // It needs batched Hessians.
        if answer != Answer::Products {
            compare("golden_rule_rate", &|pair| {
                let seed = wells.golden_seed(-0.25, 2.8, -1.1);
                let rate = golden_rule_rate(pair, &seed, &two_elements());
                rate.unwrap().calls.unwrap()
            });
        }
    }
}

#[test]
fn a_rate_names_the_source_of_its_hessians() {
    use HessianSource::{Path, Surface, Surrogate};

    let wells = Wells::new(1.0, 0.5, 4.0);
    let seed = wells.seed(&wells.exact(), 0.1);
    let options = LobattoSurrogateOptions::default();
    // Only the reactant learns. The product is itself in every phase.
    let learner = FittedHessian::new(wells.surface(0), wells.surface(0));
    let mut pair = wells.pair_of(learner, wells.surface(1));
    let direct = lobatto_golden_rule_rate(&mut pair, &seed, &options.base).unwrap();
    assert_eq!(direct.hessian_source, [Surface; 2]);
    assert_eq!(direct.error.hessians, Some(0.0));
    let fitted = lobatto_golden_rule_surrogate_rate(&mut pair, &seed, &options).unwrap();
    assert_eq!(fitted.hessian_source, [Surrogate, Surface]);
    assert_eq!((fitted.error.hessians, fitted.error.total()), (None, None));

    let refinement = PathCurvatureOptions::default();
    let sampled = lobatto_golden_rule_path_rate(
        &mut pair,
        &direct.orbit,
        &seed,
        &options.base,
        &refinement,
        &mut true_hessians,
    )
    .unwrap();
    let order = sampled.levels.last().unwrap().order;
    assert_eq!(sampled.rate.hessian_source, [Path { order }; 2]);
    assert_agreement(&sampled, &refinement);

    // Nothing is known about Hessians along the path that the caller brings along.
    let given = Curvature::Path(&sampled.curvature);
    let brought =
        lobatto_golden_rule_prefactor(&mut pair, &direct.orbit, &seed, &options.base, given)
            .unwrap();
    assert_eq!(brought.hessian_source, [Path { order }; 2]);
    assert_eq!(
        (brought.error.hessians, brought.error.total()),
        (None, None)
    );

    // The surfaces as they are include a surface that is left on its fit.
    pair.reactant.set_phase(Phase::Orbit);
    let left = lobatto_golden_rule_prefactor(
        &mut pair,
        &direct.orbit,
        &seed,
        &options.base,
        Curvature::Surface,
    )
    .unwrap();
    assert_eq!(left.hessian_source, [Surrogate, Surface]);
}

#[test]
fn a_wrong_curvature_across_the_path_shifts_the_rate_from_a_fit() {
    // 1400 per centimetre at 300 K is `beta hbar omega = 6.714`.
    let omega = 6.714 / 4.0;
    let across =
        |factor: f64| Wells::new(1.0, 0.5, 4.0).with_mode([omega * factor.sqrt(); 2], [0.0; 2]);
    let wells = across(1.0);
    let exact = wells.exact().log_rate;
    let seed = wells.seed(&wells.exact(), 0.1);
    let options = LobattoSurrogateOptions::default();
    let shift = |factor: f64| {
        let mut pair = wells.fitted_pair(&across(factor));
        let fitted = lobatto_golden_rule_surrogate_rate(&mut pair, &seed, &options).unwrap();
        fitted.log_rate - exact
    };
    for factor in [0.8_f64, 0.9, 1.1, 1.5] {
        let half = 0.5 * omega * wells.beta;
        let expected = half.sinh().ln() - (factor.sqrt() * half).sinh().ln();
        assert_close("change of ln k", shift(factor), expected, 1e-9);
    }
    assert_close("10 % too large", shift(1.1), -0.16, 0.005);
}

#[test]
fn a_true_hessian_never_comes_from_the_fit() {
    let wells = Wells::new(1.0, 0.5, 4.0);
    let exact = wells.exact();
    let seed = wells.seed(&exact, 0.1);
    let stiffer = wells.clone().stiffer(1.5);
    let learners = || {
        let [reactant, product] =
            [0, 1].map(|s| FittedHessian::new(wells.surface(s), stiffer.surface(s)));
        wells.pair_of(reactant, product)
    };
    let options = LobattoSurrogateOptions::default();
    let mut pair = learners();
    let orbit = lobatto_golden_rule_surrogate_orbit(&mut pair, &seed, &options, None).unwrap();
    let refinement = PathCurvatureOptions::default();
    let sampled = lobatto_golden_rule_path_rate(
        &mut pair,
        &orbit,
        &seed,
        &options.base,
        &refinement,
        &mut true_hessians,
    )
    .unwrap();
    assert_close("path rate", sampled.rate.log_rate, exact.log_rate, 1e-9);
    let direct = lobatto_golden_rule_rate(&mut pair, &seed, &options.base).unwrap();
    assert_close("rate afterwards", direct.log_rate, exact.log_rate, 1e-9);

    // The rate from the fit takes the reactant from the true surface.
    let fitted = lobatto_golden_rule_surrogate_rate(&mut pair, &seed, &options).unwrap();
    let log_partition = -(2.0 * (0.5 * wells.beta).sinh()).ln();
    assert_close("ln Z_R", fitted.log_partition, log_partition, 1e-12);
    let direct = lobatto_golden_rule_rate(&mut pair, &seed, &options.base).unwrap();
    assert_close("rate after the fit", direct.log_rate, exact.log_rate, 1e-9);

    // Without a pass on the fit the Newton matrix asks for six Hessians.
    let no_pass = LobattoSurrogateOptions {
        max_surrogate_passes: 0,
        ..Default::default()
    };
    let mut stiffness = Vec::new();
    let mut hessians = |pair: &mut DiabaticPair<_, _>, points: &[PathPoint]| {
        let samples = true_hessians(pair, points)?;
        stiffness.extend(samples.iter().map(|sample| sample.hessian[0]));
        Ok(samples)
    };
    let orbit =
        lobatto_golden_rule_surrogate_orbit(&mut learners(), &seed, &no_pass, Some(&mut hessians));
    assert_eq!(stiffness, [1.0; 6]);
    assert!(orbit.unwrap().direct_iterations() > 0);

    // Without any it takes the ones of the fit. The gradients still belong to
    // the phase of the path.
    let from_fit = LobattoSurrogateOptions {
        direct_iterations: 60,
        ..no_pass
    };
    let mut pair = learners();
    let orbit = lobatto_golden_rule_surrogate_orbit(&mut pair, &seed, &from_fit, None).unwrap();
    assert!(orbit.direct_iterations() > 1);
    assert_close("action", orbit.action(), exact.action, 1e-10);
    let elsewhere = [
        pair.reactant.saddle_gradients,
        pair.product.saddle_gradients,
    ];
    assert_eq!(elsewhere, [0; 2]);
}

/// Wells of frequency one at -1 and 1 with a second mode. Its stiffness is a
/// function of the fraction of the way from the hop at 0 to the turning point.
/// The path stays on the first axis.
fn channel(stiffness: fn(f64) -> f64) -> DiabaticPair<impl Pes, impl Pes> {
    let turning = 1.0 - 1.0 / 1.0_f64.cosh();
    let [reactant, product] = [-1.0, 1.0].map(|centre| {
        surface_from(move |x| {
            let (away, k) = (x[0] - centre, stiffness(x[0].abs() / turning));
            let energy = 0.5 * (away * away + k * x[1] * x[1]);
            (energy, vec![away, k * x[1]], vec![1.0, 0.0, 0.0, k])
        })
    });
    DiabaticPair::new(reactant, product, 0.05, 1.0, vec![1.0; 2], 4.0).unwrap()
}

fn channel_seed() -> LobattoGoldenSeed {
    LobattoGoldenSeed {
        hop: vec![0.1, 0.0],
        tau: 2.1,
        reactant: vec![-1.0, 0.0],
        reactant_energy_override: None,
        turning_reactant: None,
        turning_product: None,
    }
}

/// Path rate of [`channel`] and the rate with a Hessian at every node.
fn channel_rates(
    stiffness: fn(f64) -> f64,
    elements: usize,
    refinement: &PathCurvatureOptions,
) -> (
    Result<PathCurvatureRate, SiError>,
    Result<LobattoGoldenRate, SiError>,
) {
    let options = LobattoGoldenOptions {
        elements_reactant: elements,
        elements_product: elements,
        ..Default::default()
    };
    let (mut pair, seed) = (channel(stiffness), channel_seed());
    let orbit = lobatto_golden_rule_orbit(&mut pair, &seed, &options).unwrap();
    let sampled = lobatto_golden_rule_path_rate(
        &mut pair,
        &orbit,
        &seed,
        &options,
        refinement,
        &mut true_hessians,
    );
    let full =
        lobatto_golden_rule_prefactor(&mut pair, &orbit, &seed, &options, Curvature::Surface);
    (sampled, full)
}

#[test]
fn a_change_between_the_first_three_points_is_not_taken_for_converged() {
    let refinement = PathCurvatureOptions {
        max_order: 16,
        ..PathCurvatureOptions::default()
    };
    // The step is antisymmetric about the middle, so the parabola through three
    // points is the line through the two at the ends.
    let step = |fraction: f64| 4.0 + 2.4 * ((fraction - 0.5) / 0.15).tanh();
    let (sampled, full) = channel_rates(step, 6, &refinement);
    let sampled = sampled.unwrap();
    assert_agreement(&sampled, &refinement);
    assert_close(
        "ln k",
        sampled.rate.log_rate,
        full.unwrap().log_rate,
        refinement.tolerance,
    );

    // The dip makes a fluctuation unstable. None of the first three points is
    // in it.
    let dip = |fraction: f64| 1.0 - 20.0 * (-((fraction - 0.25) / 0.06).powi(2)).exp();
    let (sampled, full) = channel_rates(dip, 6, &refinement);
    for refused in [full, sampled.map(|sampled| sampled.rate)] {
        assert!(
            matches!(
                refused,
                Err(SiError::Golden(GoldenRefusal::OrbitIndex { .. }))
            ),
            "{refused:?}"
        );
    }
}

#[test]
fn a_path_rate_that_did_not_converge_is_refused_with_its_orders() {
    // A narrow ridge across the path in the middle of each panel.
    let ridge = |fraction: f64| 4.0 + 60.0 * (-((fraction - 0.5) / 0.05).powi(2)).exp();
    let refinement = PathCurvatureOptions::default();
    let (refused, full) = channel_rates(ridge, 12, &refinement);
    let Err(SiError::PathCurvature(PathCurvatureRefusal::NotConverged { levels, tolerance })) =
        refused
    else {
        panic!("{refused:?}");
    };
    assert_eq!(tolerance, refinement.tolerance);
    let orders: Vec<_> = levels
        .iter()
        .map(|level| (level.order, level.hessians))
        .collect();
    assert_eq!(orders, [(1, 4), (2, 6), (4, 10), (8, 18)]);
    let [.., coarse, fine] = [1, 2, 3].map(|at: usize| levels[at].log_rate.unwrap());
    assert!((fine - coarse).abs() > tolerance, "{levels:?}");
    // The last order is off by more than the tolerance, and more points repair it.
    let full = full.unwrap().log_rate;
    assert!((fine - full).abs() > tolerance, "{fine} and {full}");
    let more = PathCurvatureOptions {
        max_order: 128,
        ..refinement
    };
    let (sampled, _) = channel_rates(ridge, 12, &more);
    let sampled = sampled.unwrap();
    assert_agreement(&sampled, &more);
    assert_close("ln k", sampled.rate.log_rate, full, tolerance);
}

#[test]
fn a_gradient_that_does_not_belong_to_the_path_is_refused_at_once() {
    let wells = Wells::new(1.0, 0.5, 4.0);
    let options = LobattoGoldenOptions::default();
    let refinement = PathCurvatureOptions::default();
    // The decision does not depend on the unit of energy.
    for scale in [1.0, 1e-12] {
        let wells = wells.clone().in_units(scale);
        let seed = wells.seed(&wells.exact(), 0.1);
        let mut pair = wells.pair();
        let orbit = lobatto_golden_rule_orbit(&mut pair, &seed, &options).unwrap();
        // The calculation number `at` finds a state with another slope.
        let mut path_rate = |at: usize, jump: f64| {
            let mut asked = 0;
            let mut hessians = |pair: &mut DiabaticPair<_, _>, points: &[PathPoint]| {
                let mut samples = true_hessians(pair, points)?;
                if let Some(sample) = at.checked_sub(asked).and_then(|at| samples.get_mut(at)) {
                    sample.gradient[0] += jump;
                }
                asked += points.len();
                Ok(samples)
            };
            let got = lobatto_golden_rule_path_rate(
                &mut pair,
                &orbit,
                &seed,
                &options,
                &refinement,
                &mut hessians,
            );
            (got, asked)
        };
        // The slope of the product at the hop is the largest one.
        let steepest = 1.25 * scale;
        for (at, orders) in [(0, 1), (3, 1), (5, 2), (9, 3)] {
            let (refused, asked) = path_rate(at, 0.02 * steepest);
            let Err(SiError::PathCurvature(PathCurvatureRefusal::GradientGap {
                levels,
                largest,
                tolerance,
            })) = refused
            else {
                panic!("{refused:?}");
            };
            assert_eq!(tolerance, refinement.gradient_tolerance);
            assert_close("largest component", largest / steepest, 1.0, 0.01);
            assert_eq!(
                (levels.len(), asked),
                (orders, 2 * ((1 << (orders - 1)) + 1))
            );
            let (last, before) = levels.split_last().unwrap();
            assert_close("gap", last.gradient_gap / steepest, 0.02, 1e-9);
            assert!(last.log_rate.is_none(), "{levels:?}");
            assert!(before.iter().all(|level| level.log_rate.is_some()));

            let (accepted, _) = path_rate(at, 0.005 * steepest);
            let gaps: Vec<f64> = accepted
                .unwrap()
                .levels
                .iter()
                .map(|level| level.gradient_gap / steepest)
                .collect();
            assert_close("gap", gaps[orders - 1], 0.005, 1e-9);
        }
    }
}

#[test]
fn hessians_of_another_path_are_refused() {
    let options = LobattoGoldenOptions::default();
    let sample = |wells: &Wells, options: &LobattoGoldenOptions| {
        let seed = wells.seed(&wells.exact(), 0.1);
        let mut pair = wells.pair();
        let orbit = lobatto_golden_rule_orbit(&mut pair, &seed, options).unwrap();
        lobatto_golden_rule_path_rate(
            &mut pair,
            &orbit,
            &seed,
            options,
            &PathCurvatureOptions::default(),
            &mut true_hessians,
        )
        .unwrap()
    };
    let wells = Wells::new(1.0, 0.5, 4.0).with_mode([2.0; 2], [0.0; 2]);
    let seed = wells.seed(&wells.exact(), 0.1);
    let own = sample(&wells, &options);
    let rate_with = |curvature: &OrbitCurvature| {
        let path = Curvature::Path(curvature);
        lobatto_golden_rule_prefactor(&mut wells.pair(), &own.rate.orbit, &seed, &options, path)
    };

    // The same path on other elements.
    let finer = LobattoGoldenOptions {
        elements_reactant: 3,
        elements_product: 3,
        degree: 6,
        ..options.clone()
    };
    let same = rate_with(&sample(&wells, &finer).curvature).unwrap();
    assert_close("ln k", same.log_rate, own.rate.log_rate, 1e-9);

    let stiffer = wells.clone().stiffer(1.5);
    // Both have the same geometries. The second one also has the same period.
    let slower = Wells {
        epsilon: 0.25 * wells.epsilon,
        beta: 2.0 * wells.beta,
        ..wells.clone().stiffer(0.25)
    };
    let heavier = wells.clone().in_units(4.0);
    let fewer = Wells::new(1.0, 0.5, 4.0);
    for (other, reason) in [
        (stiffer, "away from its place"),
        (slower, "another period"),
        (heavier, "other masses"),
        (fewer, "1 coordinates"),
    ] {
        let refused = rate_with(&sample(&other, &options).curvature);
        let Err(SiError::Value(text)) = &refused else {
            panic!("{reason}: {refused:?}");
        };
        assert!(text.contains(reason), "{text}");
    }

    // For the Newton matrix the Hessians may come from another path, but not from
    // another molecule.
    let start = |curvature: OrbitCurvature| {
        let options = LobattoSurrogateOptions {
            max_surrogate_passes: 0,
            initial_curvature: Some(curvature),
            ..Default::default()
        };
        lobatto_golden_rule_surrogate_orbit(&mut wells.pair(), &seed, &options, None)
    };
    let warmer = Wells {
        beta: 3.5,
        ..wells.clone()
    };
    let found = start(sample(&warmer, &options).curvature).unwrap();
    assert_close("action", found.action(), own.rate.orbit.action(), 1e-12);
    let refused = start(sample(&Wells::new(1.0, 0.5, 4.0), &options).curvature);
    assert!(matches!(refused, Err(SiError::Value(_))), "{refused:?}");
}

#[test]
fn an_order_that_cannot_converge_is_refused_before_a_hessian() {
    let wells = Wells::new(1.0, 0.5, 4.0);
    let seed = wells.seed(&wells.exact(), 0.1);
    let options = LobattoGoldenOptions::default();
    let mut pair = wells.pair();
    let orbit = lobatto_golden_rule_orbit(&mut pair, &seed, &options).unwrap();
    let default = PathCurvatureOptions::default();
    for refinement in [
        PathCurvatureOptions {
            max_order: 2,
            ..default
        },
        PathCurvatureOptions {
            max_order: 6,
            ..default
        },
        PathCurvatureOptions {
            tolerance: 0.0,
            ..default
        },
        PathCurvatureOptions {
            gradient_tolerance: 0.0,
            ..default
        },
    ] {
        let refused = lobatto_golden_rule_path_rate(
            &mut pair,
            &orbit,
            &seed,
            &options,
            &refinement,
            &mut |_: &mut DiabaticPair<_, _>, _: &[PathPoint]| panic!("a Hessian was asked for"),
        );
        assert!(matches!(refused, Err(SiError::Value(_))), "{refused:?}");
    }
}

#[test]
fn a_reactant_beside_its_minimum_is_refused_or_minimized() {
    let wells = Wells::new(1.0, 0.5, 4.0);
    let exact = wells.exact();
    let seed = LobattoGoldenSeed {
        reactant: vec![-1.1],
        ..wells.seed(&exact, 0.1)
    };
    let options = LobattoGoldenOptions::default();
    let refused = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options);
    assert!(
        matches!(
            refused,
            Err(SiError::Gamma2(Gamma2Refusal::ReactantOptimization { .. }))
        ),
        "{refused:?}"
    );
    let minimized = wells.golden(-0.25, 2.8, -1.1).unwrap();
    assert_close("ln k", minimized.log_rate, exact.log_rate, 1e-10);
}

#[test]
fn a_given_energy_does_not_hide_a_reactant_beside_its_minimum() {
    let wells = Wells::new(1.0, 0.5, 4.0);
    let exact = wells.exact();
    let inputs = |x: f64, check: &ReactantCheck, energy: Option<f64>, force: Option<f64>| {
        let seed = LobattoGoldenSeed {
            reactant: vec![x],
            reactant_energy_override: energy,
            ..wells.seed(&exact, 0.1)
        };
        let options = LobattoGoldenOptions {
            reactant_check: check.clone(),
            reactant_hessian_override: force.map(|force| vec![force]),
            ..Default::default()
        };
        (seed, options)
    };
    let rate = |x: f64, check: &ReactantCheck, energy, force| {
        let (seed, options) = inputs(x, check, energy, force);
        lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options)
    };
    let given = [None, Some(0.0)].map(|energy| [None, Some(1.0)].map(|force| (energy, force)));

    // The minimum is at -1 and the force constant is one, so the geometry at -1.1 lies
    // 0.02 k_B T above the minimum and the one at -1.05 lies 0.005 k_B T above it.
    for (energy, force) in given.concat() {
        for check in [ReactantCheck::Surface, ReactantCheck::Gradient(vec![-0.1])] {
            let refused = rate(-1.1, &check, energy, force);
            assert!(
                matches!(
                    refused,
                    Err(SiError::Gamma2(Gamma2Refusal::ReactantOptimization { .. }))
                ),
                "{check:?}, {energy:?}, {force:?}: {refused:?}"
            );
        }
        for check in [ReactantCheck::Surface, ReactantCheck::Gradient(vec![-0.05])] {
            let got = rate(-1.05, &check, energy, force).unwrap();
            assert_close("height", got.error.reactant.unwrap(), 0.005, 1e-12);
            let missed = if energy.is_none() { 0.005 } else { 0.0 };
            assert_close("ln k", got.log_rate, exact.log_rate + missed, 1e-10);
        }
    }
    let (seed, options) = inputs(-1.1, &ReactantCheck::Surface, Some(0.0), Some(1.0));
    let beads = rpi_golden_rule_rate(&mut wells.pair(), &seed, [16; 2], &options);
    assert!(matches!(beads, Err(SiError::Gamma2(_))), "{beads:?}");

    // Energy and Hessian of another surface say nothing about the gradient of this one.
    let other = ReactantCheck::OtherSurface;
    let unchecked = rate(-1.1, &other, Some(0.0), Some(1.0)).unwrap();
    assert_eq!(
        (unchecked.error.reactant, unchecked.error.total()),
        (None, None)
    );
    assert_close("ln k", unchecked.log_rate, exact.log_rate, 1e-10);
    let unusable = [vec![], vec![0.0; 2], vec![f64::NAN]].map(ReactantCheck::Gradient);
    for (check, energy, force) in [
        (&other, None, None),
        (&other, Some(0.0), None),
        (&other, None, Some(1.0)),
        (&unusable[0], Some(0.0), Some(1.0)),
        (&unusable[1], None, None),
        (&unusable[2], Some(0.0), None),
    ] {
        let refused = rate(-1.0, check, energy, force);
        assert!(
            matches!(refused, Err(SiError::Value(_))),
            "{check:?}, {energy:?}, {force:?}: {refused:?}"
        );
    }

    // Only a gradient of the surface costs an evaluation.
    let calls = |check: &ReactantCheck| {
        let got = rate(-1.0, check, Some(0.0), Some(1.0));
        got.unwrap().calls
    };
    let mut expected = calls(&other);
    assert_eq!(calls(&ReactantCheck::Gradient(vec![0.0])), expected);
    expected.gradients += 1;
    assert_eq!(calls(&ReactantCheck::Surface), expected);
}

#[test]
fn a_tolerance_that_accepts_any_path_is_refused() {
    let wells = Wells::new(1.0, 0.5, 4.0);
    let seed = wells.seed(&wells.exact(), 0.1);
    for newton_tolerance in [f64::NAN, 0.0, -1.0, 0.11, 10.0, f64::INFINITY] {
        let options = LobattoGoldenOptions {
            newton_tolerance,
            ..Default::default()
        };
        let refused = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options);
        assert!(
            matches!(
                refused,
                Err(SiError::Golden(GoldenRefusal::NewtonTolerance))
            ),
            "{newton_tolerance}: {refused:?}"
        );
    }

    let options = LobattoGoldenOptions {
        newton_goal: Some(f64::NAN),
        ..Default::default()
    };
    let refused = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options);
    assert!(matches!(
        refused,
        Err(SiError::Golden(GoldenRefusal::NewtonTolerance))
    ));

    // So far from the origin two neighbouring coordinates differ by 0.5, and the
    // rounding error of the gradient is above one.
    let mut far = wells;
    for centre in &mut far.centre {
        centre[0] += 4e15;
    }
    let seed = far.seed(&far.exact(), 0.0);
    let refused =
        lobatto_golden_rule_rate(&mut far.pair(), &seed, &LobattoGoldenOptions::default());
    let Err(SiError::Golden(
        GoldenRefusal::HoppingPoint {
            residual,
            tolerance,
            ..
        }
        | GoldenRefusal::StationaryTau {
            residual,
            tolerance,
            ..
        },
    )) = refused
    else {
        panic!("{refused:?}");
    };
    assert!(residual > tolerance, "{residual} and {tolerance}");
    assert_eq!(tolerance, 0.1);
}

#[test]
fn a_long_path_converges_to_the_rounding_of_its_duration() {
    // The product has a small part of the period. The rounding of `tau` is that of the
    // whole period, also in the duration of this part.
    for (epsilon, beta, elements, newton_tolerance) in
        [(0.5, 400.0, 16, 1e-14), (1.5, 3000.0, 8, 1e-11)]
    {
        let wells = Wells::new(1.0, epsilon, beta);
        let options = LobattoGoldenOptions {
            elements_reactant: elements,
            elements_product: elements,
            newton_tolerance,
            ..Default::default()
        };
        let seed = wells.seed(&wells.exact(), 0.0);
        let orbit = lobatto_golden_rule_orbit(&mut wells.pair(), &seed, &options)
            .unwrap_or_else(|error| panic!("beta {beta}: {error}"));
        let (residual, tolerance) = (orbit.residual(), orbit.tolerance());
        assert!(
            residual <= tolerance && tolerance > newton_tolerance && tolerance < 1e-8,
            "beta {beta}: {residual} and {tolerance}"
        );
    }
}

#[test]
fn a_path_of_another_pair_is_refused() {
    let wells = Wells::new(1.0, 0.5, 4.0).with_mode([2.0; 2], [0.0; 2]);
    let seed = wells.seed(&wells.exact(), 0.1);
    let options = LobattoGoldenOptions::default();
    let own = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options).unwrap();
    let rate_on = |wells: &Wells, curvature: Curvature<'_>| {
        lobatto_golden_rule_prefactor(&mut wells.pair(), &own.orbit, &seed, &options, curvature)
    };
    let path_rate_on = |wells: &Wells| {
        lobatto_golden_rule_path_rate(
            &mut wells.pair(),
            &own.orbit,
            &seed,
            &options,
            &PathCurvatureOptions::default(),
            &mut true_hessians,
        )
        .map(|sampled| sampled.rate)
    };
    let same = rate_on(&wells, Curvature::Surface).unwrap();
    assert_eq!(same.log_rate, own.log_rate);
    // The two ends of each panel are evaluated for the comparison.
    assert_eq!(same.calls.gradients, own.calls.gradients + 4);

    let other = |change: fn(&mut Wells)| {
        let mut other = wells.clone();
        change(&mut other);
        other
    };
    // The first one has the same energies and gradients everywhere, and the second
    // one also the same masses and the same period.
    let units = "other masses, another period or another hbar";
    // `k_B T` is 0.25. The second mode has the stiffness 4 and rests on the path, so
    // its shift changes the gradient and hardly the energy. The largest component of
    // the gradient is 1.25.
    let surfaces = "other surfaces";
    for (reason, wells) in [
        (
            units,
            other(|wells| {
                wells.masses = vec![4.0; 2];
                wells.omega = [vec![0.5, 1.0], vec![0.5, 1.0]];
            }),
        ),
        (units, other(|wells| (wells.hbar, wells.beta) = (2.0, 2.0))),
        (units, other(|wells| wells.beta = 5.0)),
        (surfaces, other(|wells| wells.epsilon += 0.0026)),
        (surfaces, other(|wells| wells.centre[1][1] = 0.0033)),
    ] {
        for refused in [
            rate_on(&wells, Curvature::Surface),
            rate_on(&wells, Curvature::Surrogate),
            path_rate_on(&wells),
        ] {
            let Err(SiError::Value(text)) = &refused else {
                panic!("{reason}: {refused:?}");
            };
            assert!(text.contains(reason), "{text}");
        }
    }
    for wells in [
        other(|wells| wells.epsilon += 0.0024),
        other(|wells| wells.centre[1][1] = 0.0029),
    ] {
        rate_on(&wells, Curvature::Surface).unwrap();
        path_rate_on(&wells).unwrap();
    }
}

#[test]
fn an_unstable_fluctuation_is_refused() {
    // Each soft product mode makes the trace diverge. Two of them have the sign
    // of a stable path.
    let one = Wells::new(1.0, -6.0, 4.0).with_mode([3.0, 0.5], [0.0; 2]);
    let two = one.clone().with_mode([3.0, 0.5], [0.0; 2]);
    for wells in [&one, &two] {
        let refused = wells.golden(2.3, -1.08, -1.0);
        assert!(
            matches!(
                refused,
                Err(SiError::Golden(GoldenRefusal::OrbitIndex { .. }))
            ),
            "{refused:?}"
        );
    }
    // A ring polymer of that path counts it too, and says with how many beads,
    // because too few beads can miscount a stable path.
    let seed = LobattoGoldenSeed {
        hop: vec![2.3, 0.0],
        tau: -1.08,
        ..one.seed(&one.exact(), 0.0)
    };
    let refused = rpi_golden_rule_rate(
        &mut one.pair(),
        &seed,
        [12, 48],
        &LobattoGoldenOptions::default(),
    );
    let text = refused.unwrap_err().to_string();
    assert!(text.contains("with 12 and 48 beads"), "{text}");
}

#[test]
fn both_bases_give_the_square_of_the_fluctuation_factor() {
    let wells = Wells::new(1.0, 0.5, 4.0);
    let panels = wells.golden(-0.25, 2.8, -1.0).unwrap();
    let seed = GoldenSeed {
        hop: vec![-0.25],
        tau: 2.8,
        coefficients: [vec![0.0; 12], vec![0.0; 12]],
        reactant: vec![-1.0],
    };
    let sines = GoldenOptions::new(12, SegmentBasis::Cosine).unwrap();
    let sines = golden_rule_rate(&mut wells.pair(), &seed, &sines).unwrap();
    // On harmonic surfaces of one frequency the factor is the partition
    // function of the well.
    let partition = 0.5 / (0.5 * wells.beta).sinh();
    assert!(sines.calls.is_none());
    for rate in [&panels, &sines] {
        assert_close("C_0 C_1 / C", rate.van_vleck, partition.powi(2), 1e-7);
        assert_close("ln Z_R", rate.reactant_hill, partition.ln(), 1e-7);
    }
    // The operators at the hop are `tanh(T / 2)` and `1 / tanh(T / 2)` for a
    // segment of duration `T`.
    for (found, duration) in panels
        .segment_hill
        .iter()
        .zip([panels.tau, 4.0 - panels.tau])
    {
        assert_close(
            "ln|det(-Delta)|",
            *found,
            (2.0 / duration.sinh()).ln(),
            1e-9,
        );
    }
}

#[test]
fn the_bar_covers_a_mesh_that_is_too_coarse() {
    let wells = Wells::new(1.0, 0.5, 100.0);
    let got = wells.golden(-0.25, 98.6, -1.0).unwrap();
    let gap = (got.log_rate - wells.exact().log_rate).abs();
    let bar = got.bar / got.rate;
    assert!(
        gap <= bar && bar < 1.0,
        "off by {gap:.2e} with a bar of {bar:.2e}"
    );
}

#[test]
fn the_bar_covers_the_error_of_the_determinant() {
    // The ridge stiffens the mode across the path and does not move the path.
    let ridge = |fraction: f64| 1.0 + 5.0 * (-((fraction - 0.5) / 0.1).powi(2)).exp();
    let resolved = LobattoGoldenOptions {
        elements_reactant: 24,
        elements_product: 24,
        degree: 10,
        ..Default::default()
    };
    let resolved = lobatto_golden_rule_rate(&mut channel(ridge), &channel_seed(), &resolved)
        .unwrap()
        .log_rate;
    let seed = GoldenSeed {
        hop: vec![0.1, 0.0],
        tau: 2.1,
        coefficients: [Vec::new(), Vec::new()],
        reactant: vec![-1.0, 0.0],
    };
    for degree in [2, 4, 6, 8] {
        let basis = SegmentBasis::Lobatto {
            elements: 2,
            degree,
        };
        let options = GoldenOptions::new(12, basis).unwrap();
        let got = golden_rule_rate(&mut channel(ridge), &seed, &options).unwrap();
        let (gap, bar) = ((got.log_rate - resolved).abs(), got.bar / got.rate);
        assert!(
            gap <= bar && bar < 0.1,
            "degree {degree}: off by {gap:.2e} with a bar of {bar:.2e}"
        );
    }
}

#[test]
fn a_stiff_mode_is_resolved_at_any_degree_and_phase() {
    // The second mode has beta omega = 200 and does not move.
    let phase = 100.0;
    let wells = Wells::new(1.0, 0.5, 4.0).with_mode([0.5 * phase; 2], [0.0; 2]);
    let exact = wells.exact();
    let seed = wells.seed(&exact, 0.1);
    let default = LobattoGoldenOptions::default();
    for (degree, dtn_max_phase) in [
        (8, 10.0),
        (8, 30.0),
        (2, default.dtn_max_phase),
        (3, 30.0),
        (5, 30.0),
        (12, 30.0),
    ] {
        let options = LobattoGoldenOptions {
            dtn_degree: Some(degree),
            dtn_max_phase,
            ..default.clone()
        };
        let got = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options).unwrap();
        // The relative error of the phase of an element is below 2^-10 for degree
        // 2 and at least halves with every further degree.
        let bound = phase * 2.0_f64.powi(-(degree as i32) - 8);
        assert_close(
            &format!("ln k with degree {degree} and phase {dtn_max_phase}"),
            got.log_rate,
            exact.log_rate,
            bound,
        );
    }
}

#[test]
fn the_rate_does_not_depend_on_the_unit_of_energy() {
    let wells = Wells::new(1.0, 0.5, 4.0);
    let small = wells.clone().in_units(1e-12);
    assert_close(
        "closed form",
        small.exact().log_rate,
        wells.exact().log_rate,
        1e-11,
    );
    let seed = LobattoGoldenSeed {
        hop: vec![0.3],
        tau: 2.6,
        ..wells.seed(&wells.exact(), 0.0)
    };
    let got = lobatto_golden_rule_rate(&mut small.pair(), &seed, &LobattoGoldenOptions::default())
        .unwrap();
    assert_close("ln k", got.log_rate, wells.exact().log_rate, 1e-11);
}

#[test]
fn a_rate_below_the_smallest_number_keeps_its_logarithm() {
    let wells = Wells::new(20.0, 0.0, 40.0);
    let got = wells.golden(0.01, 20.0, -20.0).unwrap();
    assert_eq!(got.rate, 0.0);
    assert!(got.bar > 0.0);
    assert_close("ln k", got.log_rate, wells.exact().log_rate, 1e-3);
}
