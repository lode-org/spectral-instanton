//! The rate integrated over an internal rotation, on a molecule whose turn
//! can be made stiff or free and whose integral is known.

use std::f64::consts::PI;

use spectral_instanton::{
    directional_force, rotation_integrated_rate, ColdSystem, DirectionalProduct, Dual, Pes,
    PesDeriv, Rotation, RotationOrbit, RotationRate, RotationSettings, SiError, KB_DEFAULT,
};

fn sub(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn inner(a: [Dual; 3], b: [Dual; 3]) -> Dual {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Dihedral angle from atom `f` to atom `r` about the axis `a → b`, and its
/// gradient, for the atoms `[f, a, b, r]`.
///
/// The gradient of an atom off the axis is `u × q / |q_⊥|²`. Moving an end of
/// the axis moves the axis at the height of `f` and of `r`, which gives the
/// other two.
fn dihedral(x: &[[Dual; 3]; 4]) -> (f64, [[Dual; 3]; 4]) {
    let [f, a, b, r] = *x;
    let (g, p, q) = (sub(b, a), sub(f, a), sub(r, b));
    let length = inner(g, g).sqrt();
    let u = g.map(|v| v / length);
    let (up, uq) = (cross(u, p), cross(u, q));
    let angle = inner(up, q).re.atan2(inner(up, uq).re);
    let (high_p, high_q) = (inner(p, u) / length, inner(q, u) / length);
    let (np, nq) = (inner(up, up), inner(uq, uq));
    let df = up.map(|v| -(v / np));
    let dr = uq.map(|v| v / nq);
    let one = Dual::real(1.0);
    let da = [0, 1, 2].map(|i| high_q * dr[i] - (one - high_p) * df[i]);
    let db = [0, 1, 2].map(|i| -((one + high_q) * dr[i]) - high_p * df[i]);
    (angle, [df, da, db, dr])
}

const ATOMS: usize = 6;
const D: usize = 3 * ATOMS;
const PROTON: f64 = 1837.0;

/// A three-fold top and a single atom on the two ends of an axis that has
/// a barrier along its length. The turn has the potential `A cos 3φ / 2`,
/// and nothing else in the surface depends on it.
struct Top {
    rest: Vec<f64>,
    /// `A`, and how much of it is lost where the axis is stretched.
    hindrance: f64,
    loss: f64,
    /// `B` of `B (sin 6φ − sin 12φ / 2)`, which tells the two senses of the
    /// turn apart but vanishes a quarter of the period from the orbit.
    skew: f64,
    /// `T` of `T u cos 6φ` with `u = s²/(1 + s²)`, which is zero at the saddle.
    /// It makes the two planar orbits unstable and twists the stable one.
    twist: f64,
    /// Share of the barrier that is gone at the other planar shape.
    lowered: f64,
    /// Added to the energy, and not to the gradient, on the half of the period
    /// away from the saddle.
    jump: f64,
}

/// Pairs held by springs, with the constant.
const SPRINGS: [(usize, usize, f64); 11] = [
    (0, 2, 0.3),
    (0, 3, 0.3),
    (0, 4, 0.3),
    (2, 3, 0.1),
    (3, 4, 0.1),
    (2, 4, 0.1),
    (1, 2, 0.02),
    (1, 3, 0.02),
    (1, 4, 0.02),
    (1, 5, 0.3),
    (0, 5, 0.05),
];
const BARRIER: f64 = 0.02;
const WIDTH: f64 = 0.4;

impl Top {
    fn new(hindrance: f64, loss: f64) -> Self {
        let third = 2.0 * PI / 3.0;
        let mut rest = vec![0.0, 0.0, 0.0, 0.0, 0.0, 4.0];
        for k in 0..3 {
            let (s, c) = (third * k as f64).sin_cos();
            rest.extend([1.9 * c, 1.9 * s, -0.7]);
        }
        let (s, c) = (PI / 3.0).sin_cos();
        rest.extend([1.8 * c, 1.8 * s, 4.4]);
        Self {
            rest,
            hindrance,
            loss,
            skew: 0.0,
            twist: 0.0,
            lowered: 0.0,
            jump: 0.0,
        }
    }

    fn rotation() -> Rotation {
        Rotation {
            axis: [0, 1],
            rotor: vec![5],
            frame: vec![2, 3, 4],
        }
    }

    fn masses() -> Vec<f64> {
        [12.0, 16.0, 1.0, 1.0, 1.0, 1.0]
            .iter()
            .flat_map(|m| [m * PROTON; 3])
            .collect()
    }

    fn jet(&self, x: &[Dual]) -> (f64, Vec<Dual>) {
        let at = |i: usize| [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
        let real = Dual::real;
        let length = |i: usize, j: usize| {
            let e = sub(at(j), at(i));
            let r = inner(e, e).sqrt();
            (r, e.map(|v| v / r))
        };
        let rest = |i: usize, j: usize| {
            (0..3)
                .map(|k| (self.rest[3 * j + k] - self.rest[3 * i + k]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let mut energy = 0.0;
        let mut g = vec![real(0.0); D];
        let mut pull = |i: usize, j: usize, e: [Dual; 3], slope: Dual| {
            for k in 0..3 {
                g[3 * j + k] = g[3 * j + k] + slope * e[k];
                g[3 * i + k] = g[3 * i + k] - slope * e[k];
            }
        };
        for (i, j, k) in SPRINGS {
            let (r, e) = length(i, j);
            let s = r - real(rest(i, j));
            energy += 0.5 * k * s.re * s.re;
            pull(i, j, e, real(k) * s);
        }
        // `V/(1 + s²)²` is the barrier, `A (1 − loss s²/(1 + s²))` the
        // hindrance.
        let (r, e) = length(0, 1);
        let s = (r - real(4.0)) / real(WIDTH);
        let q = real(1.0) / (real(1.0) + s * s);
        energy += BARRIER * q.re * q.re;
        let mut slope = real(-4.0 * BARRIER / WIDTH) * s * q * q * q;
        let height = real(self.hindrance) * (real(1.0) - real(self.loss) * s * s * q);
        let twist = real(self.twist) * s * s * q;
        // `3φ` is the sum of the three dihedrals, so that no other mode feels
        // the hindrance and an exchange still leaves it alone.
        let fours = [2, 3, 4].map(|f| [f, 0, 1, 5]);
        let turns = fours.map(|four| dihedral(&four.map(at)));
        let mut sum = Dual::real(0.0);
        for (four, (angle, slopes)) in fours.iter().zip(&turns) {
            let du: f64 = slopes
                .iter()
                .flatten()
                .zip(four.map(at).iter().flatten())
                .map(|(a, b)| a.re * b.du)
                .sum();
            sum = sum + Dual::jet(*angle, du);
        }
        let (sin, cos) = sum.re.sin_cos();
        let wave = Dual::jet(0.5 * cos, -0.5 * sin * sum.du);
        let (sin2, cos2) = (2.0 * sum.re).sin_cos();
        let (sin4, cos4) = (4.0 * sum.re).sin_cos();
        energy += self.skew * (sin2 - 0.5 * sin4) + twist.re * cos2;
        let torque = height * Dual::jet(-0.5 * sin, -0.5 * cos * sum.du)
            + real(self.skew) * Dual::jet(2.0 * (cos2 - cos4), (8.0 * sin4 - 4.0 * sin2) * sum.du)
            + twist * Dual::jet(-2.0 * sin2, -4.0 * cos2 * sum.du)
            + real(self.lowered * BARRIER) * q * q * Dual::jet(0.5 * sin, 0.5 * cos * sum.du);
        for (four, (_, slopes)) in fours.iter().zip(turns) {
            for (atom, part) in four.iter().zip(slopes) {
                for k in 0..3 {
                    g[3 * atom + k] = g[3 * atom + k] + torque * part[k];
                }
            }
        }
        energy += height.re * wave.re;
        if cos > 0.0 {
            energy += self.jump;
        }
        let low = real(self.lowered * BARRIER) * q * q;
        energy -= low.re * (0.5 + wave.re);
        slope = slope + real(4.0 / WIDTH) * low * s * q * (real(0.5) + wave);
        slope = slope - real(2.0 * self.hindrance * self.loss / WIDTH) * s * q * q * wave
            + real(2.0 * self.twist / WIDTH) * s * q * q * Dual::jet(cos2, -2.0 * sin2 * sum.du);
        for k in 0..3 {
            g[3 + k] = g[3 + k] + slope * e[k];
            g[k] = g[k] - slope * e[k];
        }
        (energy, g)
    }
}

impl Pes for Top {
    fn evaluate(&mut self, xs: &[f64], n: usize, d: usize, deriv: u8) -> PesDeriv {
        assert!(d == D && xs.len() == n * d && deriv < 2);
        let (mut energy, mut gradient) = (Vec::new(), Vec::new());
        for x in xs.chunks_exact(d) {
            let x: Vec<Dual> = x.iter().map(|&v| Dual::real(v)).collect();
            let (e, g) = self.jet(&x);
            energy.push(e);
            gradient.extend(g.iter().map(|v| v.re));
        }
        PesDeriv {
            energy,
            gradient: Some(gradient),
            hessian: None,
        }
    }

    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        directional_force(x, v, |x| self.jet(x).1)
    }
}

fn solve(top: &mut Top, masses: &[f64], temperature: f64) -> Result<RotationRate, SiError> {
    let x_ts = top.rest.clone();
    let e_ts = top.evaluate(&x_ts, 1, D, 0).energy[0];
    let system = ColdSystem {
        masses,
        x_ts: &x_ts,
        e_ts,
        molecule: true,
        periodic: false,
    };
    rotation_integrated_rate(
        top,
        &system,
        temperature,
        &Top::rotation(),
        &RotationSettings::default(),
    )
}

/// Integral over its Gaussian approximation for `A cos 3φ / 2` and a
/// constant moment of inertia, with every fluctuation at a fixed mean
/// angle taken as Gaussian. The second value is that of a free turn.
fn separable(top: &Top, temperature: f64) -> [f64; 2] {
    let beta = 1.0 / (KB_DEFAULT * temperature);
    let mut slope = [0.0; D];
    for f in 2..5 {
        let four = [f, 0, 1, 5];
        let points = four.map(|i| [0, 1, 2].map(|k| Dual::real(top.rest[3 * i + k])));
        for (atom, part) in four.iter().zip(dihedral(&points).1) {
            for k in 0..3 {
                slope[3 * atom + k] += part[k].re / 3.0;
            }
        }
    }
    let inverse: f64 = slope
        .iter()
        .zip(Top::masses())
        .map(|(g, m)| g * g / m)
        .sum();
    let curvature = 4.5 * top.hindrance * inverse;
    let omega = curvature.sqrt();
    let classical = (1.0 / (2.0 * PI * beta * inverse)).sqrt();
    let gaussian = 0.5 / (0.5 * beta * omega).sinh();
    let nodes = 600;
    let mut sum = 0.0;
    for k in 0..nodes {
        let phi = 2.0 * PI / 3.0 * (k as f64 + 0.5) / nodes as f64;
        let v = 0.5 * top.hindrance * (1.0 - (3.0 * phi).cos());
        let x2 = 0.25 * beta * beta * curvature * (3.0 * phi).cos();
        let x = x2.abs().sqrt();
        let quantum = if x2 > 0.0 { x / x.sinh() } else { x / x.sin() };
        sum += (-beta * v).exp() * quantum / nodes as f64;
    }
    let period = 2.0 * PI / 3.0;
    [
        period * classical * sum / gaussian,
        period * classical / gaussian,
    ]
}

#[test]
fn a_turn_from_stiff_to_free_follows_the_separable_rotor() {
    let temperature = 170.0;
    let ratios = [0.2, 2e-2, 1e-3, 1e-5, 1e-6].map(|hindrance| {
        let mut top = Top::new(hindrance, 0.0);
        let rate = solve(&mut top, &Top::masses(), temperature).expect("rate");
        assert_eq!((rate.symmetry, rate.saddle_orbit_index), (3, 1));
        assert!(rate.bar.total() < 0.005, "{:?}", rate.bar);
        let ratio = (rate.log_kappa - rate.gaussian).exp();
        let [hindered, free] = separable(&top, temperature);
        println!(
            "{hindrance:.0e} {ratio:.5} {hindered:.5} {free:.5} {:?}",
            rate.bar
        );
        assert!(
            (ratio / hindered).ln().abs() < 3e-3,
            "{hindrance}: {ratio}, separable {hindered}"
        );
        (ratio, free)
    });
    // Stiff: the Gaussian rate, up to the anharmonicity that is left. Free:
    // the partition function of the rotor.
    assert!(ratios[0].0.ln().abs() < 0.02, "{:?}", ratios[0]);
    let (ratio, free) = ratios[4];
    assert!((ratio / free).ln().abs() < 3e-3, "{ratio}, free {free}");
}

#[test]
fn the_model_surface_has_consistent_derivatives() {
    let mut top = Top::new(5e-3, 3.0);
    top.skew = 2e-3;
    top.twist = 3e-3;
    top.lowered = 0.4;
    let x: Vec<f64> = top
        .rest
        .iter()
        .enumerate()
        .map(|(i, v)| v + 0.1 * (1.0 + i as f64).sin())
        .collect();
    let both = |top: &mut Top, x: &[f64]| {
        let jet = top.evaluate(x, 1, D, 1);
        (jet.energy[0], jet.gradient.expect("gradient"))
    };
    let g = both(&mut top, &x).1;
    let h = 1e-5;
    for i in 0..D {
        let mut moved = x.clone();
        moved[i] += h;
        let up = both(&mut top, &moved);
        moved[i] -= 2.0 * h;
        let down = both(&mut top, &moved);
        assert!((g[i] - (up.0 - down.0) / (2.0 * h)).abs() < 1e-8);
        let mut e = vec![0.0; D];
        e[i] = 1.0;
        let column = top.directional(&x, &e).expect("product").value;
        for (product, (up, down)) in column.iter().zip(up.1.iter().zip(&down.1)) {
            assert!((product - (up - down) / (2.0 * h)).abs() < 1e-7);
        }
    }
}

/// Without an exchange of equal atoms the period is the full circle, and the
/// integral holds three orbits of the kind that the Gaussian rate counts.
#[test]
fn unequal_frame_atoms_make_the_period_the_full_circle() {
    let mut masses = Top::masses();
    let mut top = Top::new(1e-3, 0.0);
    let equal = solve(&mut top, &masses, 120.0).expect("equal");
    masses[6..9].iter_mut().for_each(|m| *m *= 1.0 + 1e-6);
    let unequal = solve(&mut top, &masses, 120.0).expect("unequal");
    assert_eq!((equal.symmetry, unequal.symmetry), (3, 1));
    assert!(equal.exchange > 0.0 && unequal.exchange == 0.0);
    let copies = (unequal.log_kappa - equal.log_kappa).exp();
    assert!((copies - 3.0).abs() < 0.01, "{copies}");
}

/// A surface and its mirror image have the same rate, also where the two
/// senses of the turn differ.
#[test]
fn a_turn_with_unlike_senses_has_the_rate_of_its_mirror_image() {
    let [plain, right, left] = [0.0, 3e-4, -3e-4].map(|skew| {
        let mut top = Top::new(1e-3, 0.0);
        top.skew = skew;
        solve(&mut top, &Top::masses(), 170.0)
            .expect("rate")
            .log_kappa
    });
    println!("{plain:.6} {right:.6} {left:.6}");
    assert!((right - plain).abs() > 0.01, "the skew does nothing");
    // Rounding in the BLAS kernels moves this by about 1e-6. The bar of the rate is 2.4e-4.
    assert!((right - left).abs() < 1e-5, "{right} {left}");
}

/// The bar does not depend on how the molecule is written down. Turned by 180
/// degrees, the search runs through the same orbit from its other end.
#[test]
fn a_molecule_turned_round_keeps_its_bar() {
    let turned = [[1.0, 1.0, 1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]].map(|signs| {
        let mut top = Top::new(1e-3, 0.8);
        for (value, sign) in top.rest.iter_mut().zip(signs.iter().cycle()) {
            *value *= sign;
        }
        let rate = solve(&mut top, &Top::masses(), 170.0).expect("rate");
        (rate.log_kappa, rate.bar.coordinate)
    });
    for (rate, coordinate) in turned {
        assert!((rate - turned[0].0).abs() < 1e-6, "{turned:?}");
        let change = (coordinate / turned[0].1 - 1.0).abs();
        assert!(change < 0.01, "{turned:?}");
    }
}

/// The hindrance changes sign where the orbit goes, so the orbit from the
/// saddle turns unstable on cooling and the one turned by half a period takes
/// over. The Gaussian rate diverges there and the integral stays smooth.
#[test]
fn the_integral_is_smooth_where_the_stable_orbit_changes() {
    let mut top = Top::new(1e-3, 3.0);
    let rates = [0.0, 1.0, 2.0, 3.0, 4.0].map(|step| {
        let temperature = 1.0 / (1.0 / 140.0 + step * (1.0 / 90.0 - 1.0 / 140.0) / 4.0);
        let rate = solve(&mut top, &Top::masses(), temperature).expect("rate");
        println!(
            "{temperature:.2} {:?} {:.5} {:.5} {:?}",
            rate.gaussian_orbit, rate.gaussian, rate.log_kappa, rate.bar
        );
        rate
    });
    assert_eq!(rates[0].gaussian_orbit, RotationOrbit::Saddle);
    assert_eq!(rates[4].gaussian_orbit, RotationOrbit::HalfPeriod);
    assert_eq!(rates[4].saddle_orbit_index, 2);
    let fourth = |v: [f64; 5]| (v[0] - 4.0 * v[1] + 6.0 * v[2] - 4.0 * v[3] + v[4]).abs();
    let integrated = fourth([0, 1, 2, 3, 4].map(|i| rates[i].log_kappa));
    let gaussian = fourth([0, 1, 2, 3, 4].map(|i| rates[i].gaussian));
    assert!(
        integrated < 0.05 && gaussian > 10.0 * integrated,
        "{integrated} {gaussian}"
    );
}

/// Both planar orbits turn unstable on cooling and a twisted one between them
/// takes over. The integral stays smooth there too.
#[test]
fn a_twisted_orbit_between_two_planar_ones_is_found() {
    let mut top = Top::new(1e-3, 1.0);
    top.twist = 3e-4;
    let rates = [0.0, 1.0, 2.0, 3.0, 4.0].map(|step| {
        let temperature = 1.0 / (1.0 / 190.0 + step * (1.0 / 110.0 - 1.0 / 190.0) / 4.0);
        let rate = solve(&mut top, &Top::masses(), temperature).expect("rate");
        println!(
            "{temperature:.2} {:?} {:.5} {:.5} {:?}",
            rate.gaussian_orbit, rate.gaussian, rate.log_kappa, rate.bar
        );
        rate
    });
    assert_eq!(rates[0].gaussian_orbit, RotationOrbit::Saddle);
    assert_eq!(rates[4].gaussian_orbit, RotationOrbit::Turned);
    assert_eq!(rates[4].saddle_orbit_index, 2);
    let fourth = |v: [f64; 5]| (v[0] - 4.0 * v[1] + 6.0 * v[2] - 4.0 * v[3] + v[4]).abs();
    let integrated = fourth([0, 1, 2, 3, 4].map(|i| rates[i].log_kappa));
    let gaussian = fourth([0, 1, 2, 3, 4].map(|i| rates[i].gaussian));
    assert!(
        integrated < 0.1 && gaussian > 10.0 * integrated,
        "{integrated} {gaussian}"
    );
}

/// A jump of the energy at some angle leaves the forces as they are. The rate then
/// moves, and its bar has to hold that, whichever orbit the rate stands on.
#[test]
fn a_jump_of_the_energy_at_some_angle_is_in_the_bar() {
    for (loss, twist, temperature, orbit) in [
        (0.0, 0.0, 170.0, RotationOrbit::Saddle),
        (3.0, 0.0, 90.0, RotationOrbit::HalfPeriod),
        (1.0, 3e-4, 110.0, RotationOrbit::Turned),
    ] {
        let rate = |jump: f64| {
            let mut top = Top::new(1e-3, loss);
            top.twist = twist;
            top.jump = jump;
            solve(&mut top, &Top::masses(), temperature)
        };
        let smooth = rate(0.0).expect("smooth rate");
        assert_eq!(smooth.gaussian_orbit, orbit);
        let share = smooth.bar.energies / smooth.bar.total();
        assert!(share < 0.2, "{:?}", smooth.bar);
        for jump in [6e-5, -6e-5] {
            let jumped = rate(jump).expect("rate");
            let miss = (jumped.log_kappa - smooth.log_kappa).abs();
            let rest = jumped.bar.total() - jumped.bar.energies;
            println!("{orbit:?} {jump:e}: {miss:.4} {:?}", jumped.bar);
            assert!(miss > rest && miss < jumped.bar.total(), "{miss} {rest}");
        }
    }
    let mut top = Top::new(1e-3, 0.0);
    top.jump = -2e-3;
    let error = solve(&mut top, &Top::masses(), 170.0).expect_err("a rate over a jump");
    assert!(
        error.to_string().contains("do not fit its gradients"),
        "{error}"
    );
}

/// The barrier is flatter at the other planar shape, so that the temperature is
/// above the crossover on that part of the turn and no orbit exists there.
#[test]
fn a_turn_past_angles_without_an_orbit_is_refused() {
    let mut top = Top::new(0.1 * BARRIER, 1.0);
    top.lowered = 0.4;
    let error = solve(&mut top, &Top::masses(), 245.0).expect_err("no orbit at some angles");
    assert!(error.to_string().contains("shrinks to a point"), "{error}");
}
