//! `rate` against closed forms and against the bead route.
//!
//! In a mass-weighted coordinate `q` the barrier `V sech²(q/w)` has the orbit
//! `sinh(q/w) = √(b² − 1) cos(2πτ/β)`, `b = T_c/T`, and the instanton rate
//!
//! `ln κ = ln(2 √(π α / b)) + α (b − 1)² / b`, `α = 2π V/ω`, `ω = √(2V)/w`.
//!
//! Harmonic coordinates beside it cancel between the orbit and the saddle, in
//! any set of coordinates that a mass-weighted rotation makes of them.

use std::f64::consts::PI;

use generic_pes_rate::{
    barrier_factor, beta_from_kelvin, continue_beta, cosine_warm_start, crossover_temperature,
    rate, rate_sweep, refine_index1, GenericPesError, Jacobian, Pes, PesOut, RatePoint, RigidFrame,
    Station,
};

/// Temperature ratios `b = T_c/T` from next to the crossover to 20.
const RATIOS: [f64; 9] = [1.0001, 1.02, 1.11, 2.0, 10.0 / 3.0, 5.0, 10.0, 14.3, 20.0];

/// One hydrogen atom, a barrier of 9.8 kcal/mol and 1000 cm⁻¹ at the saddle.
const HYDROGEN: f64 = 1837.15;
const HARTREE_PER_1000_CM: f64 = 4.556_335_252_912e-3;

/// `offset + V sech²(q₀/w) + ½ Σ ω_i² q_i²` with `q = R M^(1/2) x`.
#[derive(Clone)]
struct Barrier {
    height: f64,
    width: f64,
    /// `ω_i²` of the coordinates after the first.
    springs: Vec<f64>,
    masses: Vec<f64>,
    /// Orthogonal, row by row.
    rotation: Vec<f64>,
    offset: f64,
}

impl Barrier {
    /// Unit height, unit width and unit masses.
    fn unit(springs: &[f64]) -> Self {
        let d = springs.len() + 1;
        Self {
            height: 1.0,
            width: 1.0,
            springs: springs.to_vec(),
            masses: vec![1.0; d],
            rotation: rotation(d, 0.0),
            offset: 0.0,
        }
    }

    /// The barrier of [`HYDROGEN`]. `springs` are frequencies in units of the
    /// one of the barrier.
    fn hydrogen(frequencies: &[f64]) -> Self {
        let omega = HARTREE_PER_1000_CM;
        let height = 0.0156;
        Self {
            height,
            width: (2.0 * height).sqrt() / omega,
            springs: frequencies.iter().map(|f| (f * omega).powi(2)).collect(),
            masses: vec![HYDROGEN; frequencies.len() + 1],
            ..Self::unit(frequencies)
        }
    }

    fn omega(&self) -> f64 {
        (2.0 * self.height).sqrt() / self.width
    }

    fn crossover(&self) -> f64 {
        crossover_temperature(self.omega())
    }

    fn closed_form(&self, b: f64) -> f64 {
        let alpha = 2.0 * PI * self.height / self.omega();
        (2.0 * (PI * alpha / b).sqrt()).ln() + alpha * (b - 1.0).powi(2) / b
    }

    fn station(&self, q0: f64) -> Station {
        let d = self.masses.len();
        Station {
            x: (0..d)
                .map(|a| self.rotation[a] * q0 / self.masses[a].sqrt())
                .collect(),
            masses: self.masses.clone(),
        }
    }

    fn rates(&mut self, ratios: &[f64]) -> Vec<RatePoint> {
        let crossover = self.crossover();
        let temperatures: Vec<f64> = ratios.iter().map(|b| crossover / b).collect();
        let saddle = self.station(0.0);
        let minima = [self.station(-14.0 * self.width)];
        rate(self, &saddle, &minima, &temperatures, RigidFrame::Internal).expect("rate")
    }
}

impl Pes for Barrier {
    fn evaluate(&mut self, x: &[f64], n_geom: usize, d: usize, _deriv: u8) -> PesOut {
        let mut out = PesOut {
            energy: Vec::new(),
            gradient: Vec::new(),
            hessian: Vec::new(),
        };
        let row = |i: usize| &self.rotation[i * d..(i + 1) * d];
        for x in x.chunks_exact(d).take(n_geom) {
            let mut energy = self.offset;
            let mut slope = vec![0.0; d];
            let mut curvature = vec![0.0; d];
            for i in 0..d {
                let q: f64 = (0..d)
                    .map(|a| row(i)[a] * self.masses[a].sqrt() * x[a])
                    .sum();
                if i == 0 {
                    let (tanh, sech2) = ((q / self.width).tanh(), (q / self.width).cosh().powi(-2));
                    energy += self.height * sech2;
                    slope[0] = -2.0 * self.height / self.width * sech2 * tanh;
                    curvature[0] = 2.0 * self.height / self.width.powi(2)
                        * sech2
                        * (2.0 * tanh * tanh - sech2);
                } else {
                    let k = self.springs[i - 1];
                    energy += 0.5 * k * q * q;
                    slope[i] = k * q;
                    curvature[i] = k;
                }
            }
            out.energy.push(energy);
            for a in 0..d {
                let root = self.masses[a].sqrt();
                out.gradient
                    .push(root * (0..d).map(|i| row(i)[a] * slope[i]).sum::<f64>());
            }
            for a in 0..d {
                for b in 0..d {
                    let mass = (self.masses[a] * self.masses[b]).sqrt();
                    let sum: f64 = (0..d).map(|i| row(i)[a] * curvature[i] * row(i)[b]).sum();
                    out.hessian.push(mass * sum);
                }
            }
        }
        out
    }
}

/// Product of rotations by `angle` in the planes of neighbouring axes.
fn rotation(d: usize, angle: f64) -> Vec<f64> {
    let mut r = vec![0.0; d * d];
    for i in 0..d {
        r[i * d + i] = 1.0;
    }
    let (sin, cos) = angle.sin_cos();
    for i in 0..d.saturating_sub(1) {
        for column in 0..d {
            let (p, q) = (r[i * d + column], r[(i + 1) * d + column]);
            r[i * d + column] = cos * p - sin * q;
            r[(i + 1) * d + column] = sin * p + cos * q;
        }
    }
    r
}

/// Every row is published, certified, and off the closed form by no more than
/// its own bar.
fn assert_covered(name: &str, barrier: &mut Barrier, ratios: &[f64]) {
    let points = barrier.rates(ratios);
    assert_eq!(points.len(), ratios.len());
    let mut failures = Vec::new();
    for (point, &b) in points.iter().zip(ratios) {
        let (Some(value), Some(bar)) = (point.log_kappa, point.uncertainty) else {
            failures.push(format!("{name} b={b:.2}: {:?}", point.error));
            continue;
        };
        let error = value - barrier.closed_form(b);
        println!(
            "{name} b={b:.2} error={error:.2e} bar={bar:.2e} cosines={} certified={}",
            point.cosines, point.certified
        );
        if error.abs() > bar || !point.certified {
            failures.push(format!(
                "{name} b={b:.2}: error {error:.2e}, bar {bar:.2e}, certified {}",
                point.certified
            ));
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
fn the_bar_covers_the_error_down_to_a_twentieth_of_the_crossover() {
    assert_covered("unit", &mut Barrier::unit(&[]), &RATIOS);
    assert_covered("hydrogen", &mut Barrier::hydrogen(&[]), &RATIOS);
}

#[test]
fn harmonic_coordinates_beside_the_barrier_cancel() {
    // Softer than the barrier, stiffer, and much stiffer.
    let springs = [0.4, 2.5, 3.7];
    for count in 1..=springs.len() {
        let mut unit = Barrier::unit(&springs[..count]);
        assert_covered(&format!("unit+{count}"), &mut unit, &RATIOS[..7]);
        let mut hydrogen = Barrier::hydrogen(&springs[..count]);
        assert_covered(&format!("hydrogen+{count}"), &mut hydrogen, &RATIOS[..7]);
    }
}

/// Unequal masses and rotated axes couple every coordinate to every other one
/// in the Hessian without changing the physics.
#[test]
fn coordinates_that_mix_the_barrier_with_its_surroundings_give_the_same_rate() {
    for d in [2, 3] {
        let mut barrier = Barrier::hydrogen(&[0.6, 2.2][..d - 1]);
        barrier.masses = [HYDROGEN, 12.0 * HYDROGEN, 3.3 * HYDROGEN][..d].to_vec();
        barrier.rotation = rotation(d, 0.7);
        assert_covered(&format!("rotated {d}"), &mut barrier, &RATIOS[..7]);
    }
}

#[test]
fn a_constant_added_to_the_surface_changes_no_rate() {
    let ratios = [0.7, 2.0, 5.0];
    let reference = Barrier::hydrogen(&[1.7]).rates(&ratios);
    let mut shifted = Barrier::hydrogen(&[1.7]);
    shifted.offset = -76.4;
    for (a, b) in reference.iter().zip(shifted.rates(&ratios)) {
        let (value, moved) = (
            a.log_kappa.expect("rate"),
            b.log_kappa.expect("shifted rate"),
        );
        let bar = a.uncertainty.expect("bar") + b.uncertainty.expect("shifted bar");
        assert!((value - moved).abs() <= bar, "{value} {moved} {bar:.2e}");
    }
}

/// `κ = β e^(βV) ∫₀^∞ P(E) e^(−βE) dE` with `P = 1/(1 + e^(2π(V − E)/ω))`. For
/// `u = 2π/βω > 1` the whole axis gives `(π/u)/sin(π/u)`; the part below
/// `E = 0` is a geometric series.
#[test]
fn the_uniform_rate_above_the_crossover_is_the_whole_integral() {
    for mut barrier in [Barrier::unit(&[]), Barrier::hydrogen(&[0.5, 3.0])] {
        for u in [1.1, 1.5, 3.0] {
            let beta_v = beta_from_kelvin(barrier.crossover() * u) * barrier.height;
            let mut exact = (PI / u) / (PI / u).sin();
            for k in 1..10_000 {
                let rate = k as f64 * u - 1.0;
                let term = (-rate * beta_v).exp() / rate;
                exact += if k % 2 == 1 { -term } else { term };
                if term < 1.0e-18 {
                    break;
                }
            }
            let point = &barrier.rates(&[1.0 / u])[0];
            let (value, bar) = (
                point.log_kappa.expect("rate"),
                point.uncertainty.expect("bar"),
            );
            let error = value - exact.ln();
            println!("u={u} value={value:.12} error={error:.2e} bar={bar:.2e}");
            assert_eq!(point.regime, "above");
            assert!(
                error.abs() <= bar && point.certified,
                "{u}: {error:.2e} {bar:.2e}"
            );
        }
    }
}

/// `V sech²(Δx/w) + ½ k (Δy² + Δz²)` for two atoms, `Δ` their difference.
struct Pair {
    height: f64,
    width: f64,
    spring: f64,
}

impl Pes for Pair {
    fn evaluate(&mut self, x: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesOut {
        let mut out = PesOut {
            energy: Vec::new(),
            gradient: Vec::new(),
            hessian: Vec::new(),
        };
        for x in x.chunks_exact(6).take(n_geom) {
            let q = (x[3] - x[0]) / self.width;
            let (tanh, sech2) = (q.tanh(), q.cosh().powi(-2));
            let (dy, dz) = (x[4] - x[1], x[5] - x[2]);
            out.energy
                .push(self.height * sech2 + 0.5 * self.spring * (dy * dy + dz * dz));
            let slope = [
                -2.0 * self.height / self.width * sech2 * tanh,
                self.spring * dy,
                self.spring * dz,
            ];
            let curvature = [
                2.0 * self.height / self.width.powi(2) * sech2 * (2.0 * tanh * tanh - sech2),
                self.spring,
                self.spring,
            ];
            out.gradient.extend(slope.map(|g| -g));
            out.gradient.extend(slope);
            for row in 0..6 {
                for column in 0..6 {
                    let sign = if (row < 3) == (column < 3) { 1.0 } else { -1.0 };
                    let on_axis = row % 3 == column % 3;
                    out.hessian.push(if on_axis {
                        sign * curvature[row % 3]
                    } else {
                        0.0
                    });
                }
            }
        }
        out
    }
}

/// The cell moves freely as a whole. What is left is one particle of the
/// reduced mass.
#[test]
fn a_periodic_cell_is_scored_relative_to_its_centre_of_mass() {
    let (light, heavy) = (HYDROGEN, 16.0 * HYDROGEN);
    let reduced = light * heavy / (light + heavy);
    let omega = HARTREE_PER_1000_CM;
    let height = 0.0156;
    let mut pair = Pair {
        height,
        width: (2.0 * height / reduced).sqrt() / omega,
        spring: reduced * (1.8 * omega).powi(2),
    };
    let at = |distance: f64| Station {
        x: vec![0.3, -1.0, 2.0, 0.3 + distance, -1.0, 2.0],
        masses: vec![light, light, light, heavy, heavy, heavy],
    };
    let ratios = [2.0, 5.0];
    let crossover = crossover_temperature(omega);
    let temperatures: Vec<f64> = ratios.iter().map(|b| crossover / b).collect();
    let far = -14.0 * pair.width;
    let points = rate(
        &mut pair,
        &at(0.0),
        &[at(far)],
        &temperatures,
        RigidFrame::Periodic,
    )
    .expect("rate");
    let alone = Barrier::hydrogen(&[]);
    for (point, b) in points.iter().zip(ratios) {
        let value = point
            .log_kappa
            .unwrap_or_else(|| panic!("b={b}: {:?}", point.error));
        let error = value - alone.closed_form(b);
        let bar = point.uncertainty.expect("bar");
        println!("cell b={b} error={error:.2e} bar={bar:.2e}");
        assert!(
            error.abs() <= bar && point.certified,
            "{error:.2e} {bar:.2e}"
        );
    }
}

/// `V (1 − ((r − r₀)/a)²)²` in the distance `r` of two atoms.
struct Diatomic;

const BOND: (f64, f64, f64) = (0.0156, 2.6, 0.9);

impl Pes for Diatomic {
    fn evaluate(&mut self, x: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesOut {
        let (height, r0, a) = BOND;
        let mut out = PesOut {
            energy: Vec::new(),
            gradient: Vec::new(),
            hessian: Vec::new(),
        };
        for x in x.chunks_exact(6).take(n_geom) {
            let delta = [x[3] - x[0], x[4] - x[1], x[5] - x[2]];
            let r = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
            let s = (r - r0) / a;
            out.energy.push(height * (1.0 - s * s).powi(2));
            let first = -4.0 * height * s * (1.0 - s * s) / a;
            let second = -4.0 * height * (1.0 - 3.0 * s * s) / (a * a);
            let unit = delta.map(|v| v / r);
            out.gradient.extend(unit.map(|u| -first * u));
            out.gradient.extend(unit.map(|u| first * u));
            for row in 0..6 {
                for column in 0..6 {
                    let (i, j) = (row % 3, column % 3);
                    let sign = if (row < 3) == (column < 3) { 1.0 } else { -1.0 };
                    let across = if i == j { first / r } else { 0.0 };
                    out.hessian
                        .push(sign * (across + (second - first / r) * unit[i] * unit[j]));
                }
            }
        }
        out
    }
}

/// The orbit of a free molecule has a rotational factor of its own. Without
/// it there is no rate below the crossover; above it nothing changes.
#[test]
fn a_free_molecule_is_scored_above_the_crossover_and_refused_below() {
    let (height, r0, a) = BOND;
    let at = |r: f64| Station {
        x: vec![
            0.0,
            0.0,
            0.0,
            r / 3.0_f64.sqrt(),
            r / 3.0_f64.sqrt(),
            r / 3.0_f64.sqrt(),
        ],
        masses: vec![HYDROGEN; 6],
    };
    let omega = (4.0 * height / (a * a) / (0.5 * HYDROGEN)).sqrt();
    let crossover = crossover_temperature(omega);
    let points = rate(
        &mut Diatomic,
        &at(r0),
        &[at(r0 - a)],
        &[1.5 * crossover, 0.5 * crossover],
        RigidFrame::Molecule { linear: true },
    )
    .expect("rate");
    let mut line = Barrier::unit(&[]);
    line.height = height;
    line.width = (2.0 * height).sqrt() / omega;
    let expected = &line.rates(&[1.0 / 1.5])[0];
    let bar = expected.uncertainty.expect("bar") + points[0].uncertainty.expect("bar");
    let gap = points[0].log_kappa.expect("above") - expected.log_kappa.expect("line");
    assert!(gap.abs() <= bar, "{gap:.2e} {bar:.2e}");
    assert_eq!(points[1].regime, "below");
    assert!(points[1].log_kappa.is_none(), "{:?}", points[1]);
    assert!(
        matches!(&points[1].error, Some(GenericPesError::InvalidInput(message)) if message.contains("rotational factor")),
        "{:?}",
        points[1].error
    );
}

#[test]
fn a_coordinate_without_a_force_is_refused_below_the_crossover() {
    let points = Barrier::unit(&[0.0]).rates(&[0.7, 2.0]);
    assert!(points[0].log_kappa.is_some(), "{:?}", points[0].error);
    assert!(points[1].log_kappa.is_none(), "{:?}", points[1]);
    assert!(
        matches!(&points[1].error, Some(GenericPesError::InvalidInput(message)) if message.contains("free")),
        "{:?}",
        points[1].error
    );
}

/// `sech²(x) + ½ k (y − g sech²x)²`: the orbit is a curve in the plane.
struct Curved {
    spring: f64,
    bend: f64,
}

impl Pes for Curved {
    fn evaluate(&mut self, x: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesOut {
        let mut out = PesOut {
            energy: Vec::new(),
            gradient: Vec::new(),
            hessian: Vec::new(),
        };
        for x in x.chunks_exact(2).take(n_geom) {
            let (tanh, sech2) = (x[0].tanh(), x[0].cosh().powi(-2));
            let first = -2.0 * sech2 * tanh;
            let second = 2.0 * sech2 * (2.0 * tanh * tanh - sech2);
            let gap = x[1] - self.bend * sech2;
            let (k, g) = (self.spring, self.bend);
            out.energy.push(sech2 + 0.5 * k * gap * gap);
            out.gradient.extend([first - k * gap * g * first, k * gap]);
            let mixed = -k * g * first;
            out.hessian.extend([
                second + k * (g * first).powi(2) - k * gap * g * second,
                mixed,
                mixed,
                k,
            ]);
        }
        out
    }
}

/// The ring of beads is a second discretisation of the same rate, with an
/// error in powers of `P⁻²`. Two extrapolations of three rings leave `P⁻⁶`.
fn cosines_agree_with_beads(masses: [f64; 2]) {
    let mut pes = Curved {
        spring: 3.0,
        bend: 0.45,
    };
    // At the saddle the sech² has curvature −2 and the bend adds nothing.
    let omega = (2.0 / masses[0]).sqrt();
    let crossover = crossover_temperature(omega);
    let station = |x: f64, y: f64| Station {
        x: vec![x, y],
        masses: masses.to_vec(),
    };
    let saddle = station(0.0, pes.bend);
    let ratios = [1.6, 2.5];
    let temperatures: Vec<f64> = ratios.iter().map(|b| crossover / b).collect();
    let points = rate(
        &mut pes,
        &saddle,
        &[station(-14.0, 0.0)],
        &temperatures,
        RigidFrame::Internal,
    )
    .expect("rate");
    for (point, &temperature) in points.iter().zip(&temperatures) {
        let beta = beta_from_kelvin(temperature);
        let transverse = (2.0 * (0.5 * beta * (pes.spring / masses[1]).sqrt()).sinh()).ln();
        let mut rounding = 0.0_f64;
        let rings: Vec<f64> = [64, 128, 256]
            .into_iter()
            .map(|beads| {
                let start = 1.3 * 2.0 * PI / omega;
                let mut ring =
                    cosine_warm_start(&saddle.x, &[1.0, 0.0], 0.9, start, beads, &saddle.masses);
                refine_index1(&mut ring, &mut pes, &[], 1.0e-9).expect("first ring");
                continue_beta(&mut ring, &mut pes, &[], beta, 1.0e-9).expect("ring");
                let report = barrier_factor(&ring, &mut pes, 1.0, Jacobian::SqrtS0OverTwoPi)
                    .expect("ring rate");
                rounding = rounding.max(report.uncertainty);
                report.log_kappa + transverse
            })
            .collect();
        let once = [
            (4.0 * rings[1] - rings[0]) / 3.0,
            (4.0 * rings[2] - rings[1]) / 3.0,
        ];
        let twice = (16.0 * once[1] - once[0]) / 15.0;
        let value = point
            .log_kappa
            .unwrap_or_else(|| panic!("{temperature} K: {:?}", point.error));
        let bar = point.uncertainty.expect("bar");
        let ring_bar = (twice - once[1]).abs() + rounding;
        println!(
            "curved {temperature:.1} K: cosines {value:.9} bar {bar:.1e}, beads {rings:?} -> {twice:.9} bar {ring_bar:.1e}"
        );
        assert!(point.certified, "{bar:.2e}");
        assert!(
            (value - twice).abs() <= bar + ring_bar,
            "{value} {twice} {bar:.2e} {ring_bar:.2e}"
        );
        // The bend matters: a straight orbit has another rate.
        let straight = Barrier::unit(&[]).closed_form(crossover / temperature);
        assert!((value - straight).abs() > 0.01, "{value} {straight}");
    }
}

#[test]
fn a_curved_orbit_agrees_with_the_ring_of_beads() {
    cosines_agree_with_beads([1.0, 1.0]);
}

/// Each coordinate has the spring of its own mass between two beads.
#[test]
fn the_ring_of_beads_takes_a_mass_for_each_coordinate() {
    cosines_agree_with_beads([1.0, 4.0]);
}

/// A polynomial in one coordinate of unit mass, with a barrier top at zero and
/// a minimum at a positive `minimum`.
struct Polynomial {
    coefficients: Vec<f64>,
    minimum: f64,
    /// Beyond the barrier, where the surface is no higher than the minimum.
    beyond: f64,
}

fn horner(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |sum, c| sum * x + c)
}

fn derivative(coefficients: &[f64]) -> Vec<f64> {
    let terms = coefficients.iter().enumerate().skip(1);
    terms.map(|(n, c)| n as f64 * c).collect()
}

/// The other factor of a polynomial that vanishes at `root`.
fn divided(coefficients: &[f64], root: f64) -> Vec<f64> {
    let mut carry = 0.0;
    let mut factor: Vec<f64> = coefficients[1..]
        .iter()
        .rev()
        .map(|c| {
            carry = carry * root + c;
            carry
        })
        .collect();
    factor.reverse();
    factor
}

/// Where `inside` turns from true to false between `from` and `to`, after
/// one hundred steps, returning the midpoint. It stays in this crate: the
/// predicate search in the other crate returns the last point that holds
/// and runs until the midpoint is no longer strictly inside.
fn bisect(mut from: f64, mut to: f64, inside: impl Fn(f64) -> bool) -> f64 {
    for _ in 0..100 {
        let middle = 0.5 * (from + to);
        if inside(middle) {
            from = middle;
        } else {
            to = middle;
        }
    }
    0.5 * (from + to)
}

impl Pes for Polynomial {
    fn evaluate(&mut self, x: &[f64], _n_geom: usize, _n_dof: usize, _deriv: u8) -> PesOut {
        let slope = derivative(&self.coefficients);
        let curvature = derivative(&slope);
        let on_path = |c: &[f64]| x.iter().map(|x| horner(c, *x)).collect();
        PesOut {
            energy: on_path(&self.coefficients),
            gradient: on_path(&slope),
            hessian: on_path(&curvature),
        }
    }
}

impl Polynomial {
    /// Energy, period `∮ dx/√(2(V − E))` and action `W = ∮ √(2(V − E)) dx` of
    /// the orbit that turns at `right`.
    ///
    /// With `V − E = (x − left)(right − x) R(x)` and `x = middle + half sin φ`
    /// both integrands are smooth and periodic in `φ`, so that the midpoint
    /// rule converges faster than any power.
    fn orbit(&self, right: f64) -> [f64; 3] {
        const NODES: usize = 1000;
        let mut above = self.coefficients.clone();
        let energy = horner(&above, right);
        above[0] -= energy;
        let left = bisect(self.beyond, 0.0, |x| horner(&above, x) < 0.0);
        let rest = divided(&divided(&above, right), left);
        let (middle, half) = (0.5 * (left + right), 0.5 * (right - left));
        let (mut period, mut action) = (0.0, 0.0);
        for node in 0..NODES {
            let (sin, cos) = (PI * ((node as f64 + 0.5) / NODES as f64 - 0.5)).sin_cos();
            let root = (-2.0 * horner(&rest, middle + half * sin)).sqrt();
            period += 2.0 * PI / NODES as f64 / root;
            action += 2.0 * PI / NODES as f64 * root * (half * cos).powi(2);
        }
        [energy, period, action]
    }

    /// `ln κ` from `k Q_r = (1/2π) ∫ e^(−W(E) − βE) dE` by the method of
    /// steepest descent about the energy at which the period is `β`:
    /// `κ = β √(2π/|dβ/dE|) e^(β(V − E) − W)`.
    fn log_kappa(&self, beta: f64) -> f64 {
        // Even steps of `s` for an orbit that rests longer at the minimum.
        let turn = |s: f64| self.minimum * (1.0 - (-s).exp());
        let period = |s: f64| self.orbit(turn(s))[1];
        let s = bisect(1.0e-3, 12.0, |s| period(s) < beta);
        let [energy, _, action] = self.orbit(turn(s));
        // Differences of the sixth order.
        let h = 4.0e-3;
        let pair = |n: f64| period(s + n * h) - period(s - n * h);
        let longer = (45.0 * pair(1.0) - 9.0 * pair(2.0) + pair(3.0)) / (60.0 * h);
        let lower = horner(&derivative(&self.coefficients), turn(s)) * (self.minimum - turn(s));
        beta.ln() + 0.5 * (2.0 * PI).ln() - 0.5 * (longer / lower).abs().ln()
            + beta * (self.coefficients[0] - energy)
            - action
    }
}

/// A well of frequency 1 and depth 2 on one side of the barrier and none on the
/// other. An orbit there has odd and even cosines.
fn metastable_well() -> Polynomial {
    let g = 12.0_f64.sqrt().recip();
    Polynomial {
        coefficients: vec![0.0, 0.0, -0.5, g / 3.0],
        minimum: g.recip(),
        beyond: -2.0,
    }
}

/// `2 (1 − x²)²`: a barrier of frequency `√8` between wells of frequency 4.
fn double_well() -> Polynomial {
    Polynomial {
        coefficients: vec![2.0, 0.0, -4.0, 0.0, 2.0],
        minimum: 1.0,
        beyond: -1.0,
    }
}

/// A coordinate of unit mass at rest.
fn unit_station(x: f64) -> Station {
    Station {
        x: vec![x],
        masses: vec![1.0],
    }
}

/// The rate of a barrier in one coordinate needs only the period and the action
/// of its orbits as functions of the energy: no path, no determinant.
#[test]
fn the_turning_points_of_an_orbit_give_the_same_rate() {
    // Steeper than its parabola: the small orbits have shorter periods than
    // the crossover, and the orbit next to the crossover is a large one.
    let steep = Polynomial {
        coefficients: vec![0.0, 0.0, -0.5, 0.0, -0.125, 0.0, 0.03125],
        minimum: 2.0,
        beyond: -2.0,
    };
    for (name, omega, mut pes, coldest) in [
        ("metastable well", 1.0, metastable_well(), 3.0),
        ("double well", 8.0_f64.sqrt(), double_well(), 3.0),
        // Its wells have the frequency √8. See the test after the next.
        ("steep", 1.0, steep, 2.2),
    ] {
        let crossover = crossover_temperature(omega);
        let temperatures = [1.0001, 1.2, 2.0, coldest].map(|b| crossover / b);
        let minimum = unit_station(pes.minimum);
        let points = rate(
            &mut pes,
            &unit_station(0.0),
            &[minimum],
            &temperatures,
            RigidFrame::Internal,
        )
        .expect("rate");
        for point in &points {
            let value = point
                .log_kappa
                .unwrap_or_else(|| panic!("{name} {} K: {:?}", point.temperature_k, point.error));
            let bar = point.uncertainty.expect("bar");
            let expected = pes.log_kappa(point.beta);
            println!(
                "{name} b={:.2} {value:.10} error={:.2e} bar={bar:.2e} cosines={}",
                crossover / point.temperature_k,
                value - expected,
                point.cosines
            );
            assert!(
                (value - expected).abs() <= bar && point.certified,
                "{name}: {value} {expected} {bar:.2e}"
            );
        }
    }
}

/// The rate out of a cubic well at zero temperature is `ω √(60 B/2π) e^(−B)`,
/// `B = 36V/5ω` (Caldeira and Leggett, Ann. Phys. 149, 374 (1983)). What the
/// thermal rate has beyond it falls like `e^(−βω)`, which is below `1e-13` here.
#[test]
fn a_cold_metastable_well_decays_at_its_rate_of_zero_temperature() {
    let (depth, crossover) = (2.0, crossover_temperature(1.0));
    let points = rate(
        &mut metastable_well(),
        &unit_station(0.0),
        &[unit_station(metastable_well().minimum)],
        &[5.0, 10.0, 40.0].map(|b| crossover / b),
        RigidFrame::Internal,
    )
    .expect("rate");
    for point in &points {
        let action = 36.0 * depth / 5.0;
        let log_decay = 0.5 * (60.0 * action / (2.0 * PI)).ln() - action;
        // Out of k = κ/(2πβ) e^(−βV)/Q with Q = 1/(2 sinh(β/2)).
        let beta = point.beta;
        let log_partition = -0.5 * beta - (-(-beta).exp()).ln_1p();
        let expected = log_decay + log_partition + (2.0 * PI * beta).ln() + beta * depth;
        let value = point
            .log_kappa
            .unwrap_or_else(|| panic!("{} K: {:?}", point.temperature_k, point.error));
        let bar = point.uncertainty.expect("bar");
        println!(
            "β={beta:.1} {value:.10} error={:.2e} bar={bar:.2e} cosines={}",
            value - expected,
            point.cosines
        );
        assert!(
            (value - expected).abs() <= bar && point.certified,
            "{value} {expected} {bar:.2e}"
        );
    }
}

/// An orbit between two equal wells rests in both of them, and its negative
/// eigenvalue falls like `e^(−βω/2)`, `ω` being the frequency of the wells. The
/// bar grows with its reciprocal until the orbit itself is lost.
#[test]
fn a_long_rest_in_two_equal_wells_widens_the_bar_and_is_then_refused() {
    let crossover = crossover_temperature(8.0_f64.sqrt());
    // βω = 44 and 71.
    let sweep = rate_sweep(
        &mut double_well(),
        &unit_station(0.0),
        &[unit_station(1.0), unit_station(-1.0)],
        &[crossover / 5.0, crossover / 8.0],
        RigidFrame::Internal,
    )
    .expect("sweep");
    let [wide, lost] = &sweep.points[..] else {
        panic!("{sweep:?}");
    };
    let value = wide.log_kappa.unwrap_or_else(|| panic!("{wide:?}"));
    let bar = wide.uncertainty.expect("bar");
    let expected = double_well().log_kappa(wide.beta);
    assert!(
        (value - expected).abs() <= bar && !wide.certified,
        "{value} {expected} {bar:.2e}"
    );
    assert!(lost.log_kappa.is_none(), "{lost:?}");
    assert!(
        matches!(lost.error, Some(GenericPesError::Solver(_))),
        "{lost:?}"
    );
}

/// The error of a ring falls with the square of the number of beads, but the
/// entries of its matrix grow with it. A ring of many beads has to keep the
/// rate, and its bar has to cover the distance.
#[test]
fn a_ring_of_many_beads_is_inside_its_own_bar() {
    let omega = 2.0_f64.sqrt();
    for masses in [[1.0, 1.0], [1.0, 4.0]] {
        let mut pes = Curved {
            spring: 3.0,
            bend: 0.45,
        };
        let station = |x: f64, y: f64| Station {
            x: vec![x, y],
            masses: masses.to_vec(),
        };
        let saddle = station(0.0, pes.bend);
        for ratio in [1.3, 2.5] {
            let temperature = crossover_temperature(omega) / ratio;
            let beta = beta_from_kelvin(temperature);
            let points = rate(
                &mut pes,
                &saddle,
                &[station(-14.0, 0.0)],
                &[temperature],
                RigidFrame::Internal,
            )
            .expect("rate");
            let cosines = points[0].log_kappa.expect("cosine rate");
            let transverse = (2.0 * (0.5 * beta * (pes.spring / masses[1]).sqrt()).sinh()).ln();
            let mut ring_rate = |beads: usize| {
                let start = 1.3 * 2.0 * PI / omega;
                let mut ring =
                    cosine_warm_start(&saddle.x, &[1.0, 0.0], 0.9, start, beads, &saddle.masses);
                refine_index1(&mut ring, &mut pes, &[], 1.0e-9).expect("first ring");
                continue_beta(&mut ring, &mut pes, &[], beta, 1.0e-9).expect("ring");
                let report = barrier_factor(&ring, &mut pes, 1.0, Jacobian::SqrtS0OverTwoPi)
                    .expect("ring rate");
                (report.log_kappa + transverse, report.uncertainty)
            };
            // value(P) = limit + a P^-2 + b P^-4 through three smaller rings.
            let [coarse, middle, fine] = [192, 384, 768].map(|beads| ring_rate(beads).0);
            let once = [(4.0 * middle - coarse) / 3.0, (4.0 * fine - middle) / 3.0];
            let limit = (16.0 * once[1] - once[0]) / 15.0;
            let fourth = (once[0] - limit) * 192.0_f64.powi(4) / -0.25;
            let second = (coarse - limit) * 192.0_f64.powi(2) - fourth / 192.0_f64.powi(2);
            for beads in [256, 1024, 2048, 4096] {
                let (value, bar) = ring_rate(beads);
                let p2 = (beads as f64).powi(-2);
                let distance = value - (second * p2 + fourth * p2 * p2) - cosines;
                println!(
                    "masses {masses:?} T_c/T {ratio} beads {beads}: {distance:.1e} bar {bar:.1e}"
                );
                assert!(distance.abs() <= bar + points[0].uncertainty.expect("bar"));
                assert!(bar < 1.0e-5, "{bar:.1e}");
            }
        }
    }
}
