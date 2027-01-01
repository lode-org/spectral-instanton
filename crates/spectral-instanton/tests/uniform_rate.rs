//! The rate that holds through the crossover, against exact scattering.

use spectral_instanton::{
    cold_ln_kappa, cold_ln_kappa_with_options, converged_1d_scattering, exact_eckart_rate,
    ColdCurvature, ColdOptions, ColdRate, ColdSystem, CrossoverFamily, CrossoverRate, Eckart,
    OwnOrbit, Pes, PesDeriv, SiError, KB_DEFAULT,
};

const PI: f64 = std::f64::consts::PI;

/// `V`, `V'` and `V''` of a barrier along one line.
type Profile = fn(f64) -> [f64; 3];

/// A barrier along `direction`, with a harmonic mode of stiffness `side`
/// across it in the plane.
struct Barrier {
    profile: Profile,
    direction: Vec<f64>,
    side: f64,
}

impl Barrier {
    fn line(profile: Profile) -> Self {
        Self {
            profile,
            direction: vec![1.0],
            side: 0.0,
        }
    }

    fn split(&self, x: &[f64]) -> (f64, Option<([f64; 2], f64)>) {
        let along = x.iter().zip(&self.direction).map(|(a, b)| a * b).sum();
        let across = (x.len() == 2).then(|| {
            let normal = [-self.direction[1], self.direction[0]];
            (normal, normal[0] * x[0] + normal[1] * x[1])
        });
        (along, across)
    }

    fn at(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let (along, across) = self.split(x);
        let [mut energy, slope, _] = (self.profile)(along);
        let mut gradient: Vec<f64> = self.direction.iter().map(|d| d * slope).collect();
        if let Some((normal, y)) = across {
            energy += 0.5 * self.side * y * y;
            for (g, n) in gradient.iter_mut().zip(normal) {
                *g += self.side * y * n;
            }
        }
        (energy, gradient)
    }

    fn hessian_times(&self, x: &[f64], v: &[f64]) -> Vec<f64> {
        let (along, across) = self.split(x);
        let bend = (self.profile)(along)[2] * self.split(v).0;
        let mut product: Vec<f64> = self.direction.iter().map(|d| d * bend).collect();
        if let Some((normal, _)) = across {
            let y = normal[0] * v[0] + normal[1] * v[1];
            for (p, n) in product.iter_mut().zip(normal) {
                *p += self.side * y * n;
            }
        }
        product
    }
}

impl Pes for Barrier {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        let mut energy = vec![];
        let mut gradient = vec![];
        let mut hessian = vec![];
        for x in points.chunks_exact(width).take(count) {
            let (value, slope) = self.at(x);
            energy.push(value);
            gradient.extend(slope);
            for i in 0..width {
                let unit: Vec<f64> = (0..width).map(|j| f64::from(u8::from(i == j))).collect();
                hessian.extend(self.hessian_times(x, &unit));
            }
        }
        PesDeriv {
            energy,
            gradient: (order >= 1).then_some(gradient),
            hessian: (order >= 2).then_some(hessian),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        Ok(self.hessian_times(x, v))
    }
}

fn gaussian(x: f64) -> [f64; 3] {
    let g = (-x * x).exp();
    [g, -2.0 * x * g, (4.0 * x * x - 2.0) * g]
}

/// `exp(-x² - 2x⁴)`, which narrows much faster than its parabola.
fn narrow(x: f64) -> [f64; 3] {
    let slope = 2.0 * x + 8.0 * x.powi(3);
    let g = (-x * x - 2.0 * x.powi(4)).exp();
    [g, -slope * g, (slope * slope - 2.0 - 24.0 * x * x) * g]
}

/// A Gaussian that falls faster from `|x| = 0.1` on. The third derivative
/// jumps at both places, so the curvature along an orbit has two corners.
fn seamed(x: f64) -> [f64; 3] {
    let past = (x.abs() - 0.1).max(0.0);
    let slope = 2.0 * x + 3.0 * past * past * x.signum();
    let g = (-x * x - past.powi(3)).exp();
    [g, -slope * g, (slope * slope - 2.0 - 6.0 * past) * g]
}

/// Eckart barrier whose right asymptote lies 0.5 above the left one.
fn uphill(x: f64) -> [f64; 3] {
    let t = x.tanh();
    let s = 1.0 - t * t;
    let pull = 0.25 - 2.0 * t;
    [
        1.25 + 0.25 * t - t * t,
        s * pull,
        s * (-2.0 * s - 2.0 * t * pull),
    ]
}

/// Eckart barrier along `x` with a mode of frequency `far - drop sech²x` across
/// it. Both coordinates have the mass `mass`.
struct Stiffer {
    mass: f64,
    far: f64,
    drop: f64,
}

impl Stiffer {
    /// Opacity `beta_c`, and the frequencies in units of `1/β_c`.
    fn new(beta_c: f64, far: f64, drop: f64) -> Self {
        Self {
            mass: 2.0 * (beta_c / (2.0 * PI)).powi(2),
            far: far / beta_c,
            drop: drop / beta_c,
        }
    }

    /// The rate from the orbit at `ratio` alone.
    fn alone(&mut self, beta_c: f64, ratio: f64) -> CrossoverRate {
        let masses = [self.mass; 2];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[0.0; 2],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let beta = ratio * beta_c;
        let plain = cold_ln_kappa(self, &system, beta).expect("orbit");
        OwnOrbit::new(self, &system, beta, beta_c, &plain)
            .and_then(|orbit| orbit.uniform())
            .expect("uniform")
    }

    /// The usual orbits and the closer ones.
    fn families(mut self, beta_c: f64) -> [CrossoverFamily; 2] {
        let masses = [self.mass; 2];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[0.0; 2],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let usual =
            CrossoverFamily::new(&mut self, &system, beta_c, ColdOptions::default).expect("orbits");
        let closer = CrossoverFamily::closer(
            &mut self,
            &system,
            beta_c,
            ColdOptions::default,
            &usual.orbits,
        )
        .expect("closer orbits");
        [usual, closer]
    }
}

impl Pes for Stiffer {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        let mut energy = vec![];
        let mut gradient = vec![];
        let mut hessian = vec![];
        for x in points.chunks_exact(width).take(count) {
            let y = x[1];
            let t = x[0].tanh();
            let top = 1.0 - t * t;
            let slope = -2.0 * t * top;
            let bend = top * (6.0 * t * t - 2.0);
            let frequency = self.far - self.drop * top;
            let coupling = self.mass * frequency * self.drop;
            energy.push(top + 0.5 * self.mass * (frequency * y).powi(2));
            gradient.push(slope * (1.0 - coupling * y * y));
            gradient.push(self.mass * frequency * frequency * y);
            let mixed = -2.0 * coupling * slope * y;
            hessian.push(
                bend * (1.0 - coupling * y * y) + self.mass * (self.drop * slope * y).powi(2),
            );
            hessian.extend([mixed, mixed]);
            hessian.push(self.mass * frequency * frequency);
        }
        PesDeriv {
            energy,
            gradient: (order >= 1).then_some(gradient),
            hessian: (order >= 2).then_some(hessian),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let hessian = self.evaluate(x, 1, 2, 2).hessian.expect("hessian");
        Ok(hessian
            .chunks_exact(2)
            .map(|row| row[0] * v[0] + row[1] * v[1])
            .collect())
    }
}

/// A barrier along a line whose products carry noise, and which has a second way
/// to them.
struct Noisy {
    barrier: Barrier,
    /// Largest noise of one product, relative to the direction.
    noise: f64,
    /// Whether a Hessian cannot stand for the products at its geometry. The
    /// determinant then measures the noise with products of the second way, and
    /// finds it in the Hessians that it stores where it can.
    by_phase: bool,
    /// Whether some products took another step than the rest.
    mixed: bool,
    /// Products of both ways since a table was refused and asked for a shorter step.
    asked: usize,
}

impl Noisy {
    /// The noise changes fast along the path, but rounding does not change it, so
    /// that every machine has the same noise.
    fn differenced(&self, x: &[f64], v: &[f64], phase: f64) -> Vec<f64> {
        let mut product = self.barrier.hessian_times(x, v);
        product[0] += self.noise * (1.0e4 * x[0] + phase).sin() * v[0];
        product
    }
}

impl Pes for Noisy {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        self.barrier.evaluate(points, count, width, order)
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.by_phase
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.asked += 1;
        Ok(self.differenced(x, v, 0.9))
    }

    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        self.asked += 1;
        Ok(Some(self.differenced(x, v, 2.9)))
    }

    fn shorten_a_mixed_step(&mut self) -> Result<bool, SiError> {
        self.asked = 0;
        Ok(std::mem::take(&mut self.mixed))
    }
}

struct Case {
    barrier: Barrier,
    masses: Vec<f64>,
    top: Vec<f64>,
    height: f64,
    beta_c: f64,
}

impl Case {
    /// `opacity` is the height over the higher asymptote times `β_c`.
    fn new(profile: Profile, top: f64, asymptote: f64, opacity: f64) -> Self {
        let [height, _, curvature] = profile(top);
        let beta_c = opacity / (height - asymptote);
        Self {
            barrier: Barrier::line(profile),
            masses: vec![-curvature * (beta_c / (2.0 * PI)).powi(2)],
            top: vec![top],
            height,
            beta_c,
        }
    }

    fn system(&self) -> ColdSystem<'_> {
        ColdSystem {
            masses: &self.masses,
            x_ts: &self.top,
            e_ts: self.height,
            molecule: false,
            periodic: false,
        }
    }

    fn family(&mut self) -> Result<CrossoverFamily, SiError> {
        let mut barrier = Barrier {
            profile: self.barrier.profile,
            direction: self.barrier.direction.clone(),
            side: self.barrier.side,
        };
        CrossoverFamily::new(
            &mut barrier,
            &self.system(),
            self.beta_c,
            ColdOptions::default,
        )
    }

    fn exact(&self, asymptote: f64, ratio: f64) -> f64 {
        converged_1d_scattering(
            &|x| (self.barrier.profile)(x)[0],
            self.masses[0],
            ratio * self.beta_c,
            0.0,
            asymptote,
            self.height,
            12.0,
        )
        .expect("exact rate")
        .ln_kappa
    }
}

fn assert_covers(rate: &CrossoverRate, exact: f64, place: &str) {
    let error = (rate.ln_kappa - exact).abs();
    assert!(
        error <= rate.bar.total(),
        "{place}: {} against {exact}, bar {}",
        rate.ln_kappa,
        rate.bar.total()
    );
}

#[test]
fn the_bar_covers_the_exact_eckart_rate_on_both_sides_of_the_crossover() {
    let beta_c = 1.0 / (KB_DEFAULT * 300.0);
    for opacity in [6.0, 12.0, 24.0] {
        let mut eckart = Eckart::from_opacity(opacity, 300.0).expect("barrier");
        let exact_from = eckart.clone();
        let masses = [eckart.mass];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[0.0],
            e_ts: eckart.barrier,
            molecule: false,
            periodic: false,
        };
        let family = CrossoverFamily::new(&mut eckart, &system, beta_c, ColdOptions::default)
            .expect("family");
        for ratio in [0.55, 0.7, 0.909, 0.997, 1.0, 1.003, 1.03, 1.06, 1.2] {
            let exact = exact_eckart_rate(&exact_from, 300.0 / ratio)
                .expect("exact rate")
                .log_kappa;
            let place = format!("opacity {opacity}, β/βc {ratio}");
            assert_covers(
                &family.uniform(ratio * beta_c).expect("uniform"),
                exact,
                &place,
            );
        }
        for ratio in [1.2, 2.0, 3.0] {
            let beta = ratio * beta_c;
            let plain = cold_ln_kappa(&mut eckart, &system, beta).expect("plain");
            let orbit = OwnOrbit::new(&mut eckart, &system, beta, beta_c, &plain).expect("orbit");
            // The correction of this barrier does not depend on the energy.
            let step = orbit.next_order_here - orbit.next_order;
            assert!(step.abs() < 0.02 * orbit.next_order.abs(), "{step}");
            let uniform = orbit.uniform().expect("uniform");
            let exact = exact_eckart_rate(&exact_from, 300.0 / ratio)
                .expect("exact rate")
                .log_kappa;
            let place = format!("opacity {opacity}, β/βc {ratio}, own orbit");
            assert_covers(&uniform, exact, &place);
            if ratio >= 2.0 {
                assert!((uniform.ln_kappa - plain.log_kappa).abs() < 0.1 * uniform.bar.total());
            } else {
                let from_family = family.uniform(beta).expect("uniform").ln_kappa;
                assert!((uniform.ln_kappa - from_family).abs() < 1e-3);
            }
        }
    }
}

#[test]
fn the_bar_covers_barriers_that_are_not_symmetric_eckart() {
    let cases: [(&str, Profile, f64, f64); 2] = [
        ("Gaussian", gaussian, 0.0, 0.0),
        ("uphill Eckart", uphill, 0.125_f64.atanh(), 0.5),
    ];
    for (name, profile, top, asymptote) in cases {
        let mut case = Case::new(profile, top, asymptote, 12.0);
        let family = case.family().expect("family");
        for ratio in [0.7, 0.9, 1.0, 1.1, 1.3] {
            let rate = family.uniform(ratio * case.beta_c).expect("uniform");
            let place = format!("{name}, β/βc {ratio}");
            assert_covers(&rate, case.exact(asymptote, ratio), &place);
        }
    }
}

/// The orbit of the symmetric Eckart barrier `V sech²` has the energy `V/ρ²` at
/// `β = ρβ_c`, and the curvature of its action follows from that.
#[test]
fn the_ratio_of_the_curvatures_of_the_action_is_that_of_the_eckart_barrier() {
    let mut eckart = Eckart::from_opacity(12.0, 300.0).expect("barrier");
    let masses = [eckart.mass];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &[0.0],
        e_ts: eckart.barrier,
        molecule: false,
        periodic: false,
    };
    let beta_c = 1.0 / (KB_DEFAULT * 300.0);
    for ratio in [1.05, 1.3, 2.0, 4.0, 8.0, 12.0] {
        let plain = cold_ln_kappa(&mut eckart, &system, ratio * beta_c).expect("plain");
        let found = plain.meeting.expect("a ratio");
        let exact = 4.0 / (1.0 + ratio).powi(2);
        assert!(
            (found / exact - 1.0).abs() < 1e-3,
            "{ratio}: {found} {exact}"
        );
    }
}

/// `exp(-x² - 0.45x⁴)`, smooth and narrower than its parabola.
fn narrowing(x: f64) -> [f64; 3] {
    let slope = 2.0 * x + 1.8 * x.powi(3);
    let g = (-x * x - 0.45 * x.powi(4)).exp();
    [g, -slope * g, (slope * slope - 2.0 - 5.4 * x * x) * g]
}

#[test]
fn the_bar_covers_a_smooth_barrier_that_narrows() {
    for opacity in [12.0, 24.0] {
        let mut case = Case::new(narrowing, 0.0, 0.0, opacity);
        let family = case.family().expect("family");
        for ratio in [1.0, 1.02, 1.06, 1.12, 1.2] {
            let rate = family.uniform(ratio * case.beta_c).expect("uniform");
            let place = format!("opacity {opacity}, β/βc {ratio}");
            assert_covers(&rate, case.exact(0.0, ratio), &place);
        }
        for ratio in [1.09, 1.12, 1.22, 1.4, 1.6, 2.0] {
            let beta = ratio * case.beta_c;
            let mut barrier = Barrier::line(narrowing);
            let plain = cold_ln_kappa(&mut barrier, &case.system(), beta).expect("plain");
            let orbit = OwnOrbit::new(&mut barrier, &case.system(), beta, case.beta_c, &plain)
                .expect("orbit");
            assert!(orbit.next_order_here.abs() > 1.2 * orbit.next_order.abs());
            let place = format!("opacity {opacity}, β/βc {ratio}, own orbit");
            let rate = orbit.uniform().expect("uniform");
            assert_covers(&rate, case.exact(0.0, ratio), &place);
        }
    }
}

/// `exp(-x² - c|x|³)` with `c = TENTHS / 10`. Its third derivative jumps at the
/// top, as that of a surface with an odd power of an antisymmetric coordinate.
fn ridge<const TENTHS: i32>(x: f64) -> [f64; 3] {
    let cubic = f64::from(TENTHS) / 10.0;
    let slope = 2.0 * x + 3.0 * cubic * x * x.abs();
    let g = (-x * x - cubic * x.abs().powi(3)).exp();
    [
        g,
        -slope * g,
        (slope * slope - 2.0 - 6.0 * cubic * x.abs()) * g,
    ]
}

/// A barrier whose Hessian at a geometry cannot stand for the products there
/// where `by_phase` is set.
struct Asked {
    barrier: Barrier,
    by_phase: bool,
}

impl Pes for Asked {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        self.barrier.evaluate(points, count, width, order)
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.by_phase
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.barrier.product(x, v)
    }
}

#[test]
fn one_hessian_a_geometry_serves_the_mesh_that_is_split_at_a_corner() {
    for (profile, ratio) in [
        (ridge::<1> as Profile, 1.3),
        (ridge::<10>, 1.3),
        (ridge::<1>, 2.0),
    ] {
        let mut case = Case::new(profile, 0.0, 0.0, 12.0);
        case.masses = vec![case.masses[0]; 2];
        case.top = vec![0.0; 2];
        let [alone, kept] = [true, false].map(|by_phase| {
            let mut asked = Asked {
                barrier: Barrier {
                    profile,
                    direction: vec![0.8, 0.6],
                    side: 3.0,
                },
                by_phase,
            };
            cold_ln_kappa(&mut asked, &case.system(), ratio * case.beta_c)
                .unwrap_or_else(|error| panic!("{ratio} {by_phase}: {error}"))
        });
        let apart = (alone.log_kappa - kept.log_kappa).abs();
        assert!(apart < 1e-9, "{ratio}: {apart:.3e} apart");
        assert!(
            kept.bar <= 1.01 * alone.bar,
            "{ratio}: {} {}",
            kept.bar,
            alone.bar
        );
        let (once, every) = (kept.det_hvps, alone.det_hvps);
        assert!(10 * once < 9 * every, "{ratio}: {once} against {every}");
    }
}

/// `β/βc` and `ln κ` of orbits through a corner of their curvature, solved with a target
/// of 1e-6. [`the_finer_rates_through_a_corner_are_reproduced`] solves them again.
const THROUGH_A_CORNER: [(Profile, [(f64, f64); 6]); 3] = [
    (
        ridge::<1>,
        [
            (1.22, 3.262_703_364_248),
            (1.3, 3.705_843_149_550),
            (1.4, 4.371_691_305_309),
            (1.6, 5.961_994_385_081),
            (2.0, 9.736_172_592_073),
            (3.0, 20.520_232_334_084),
        ],
    ),
    (
        ridge::<6>,
        [
            (1.22, 4.030_544_303_376),
            (1.3, 4.661_222_955_878),
            (1.4, 5.525_806_623_542),
            (1.6, 7.422_300_278_955),
            (2.0, 11.580_017_522_851),
            (3.0, 22.773_832_455_386),
        ],
    ),
    (
        ridge::<10>,
        [
            (1.22, 4.562_010_475_767),
            (1.3, 5.265_934_478_939),
            (1.4, 6.202_309_198_547),
            (1.6, 8.200_296_794_256),
            (2.0, 12.472_832_145_318),
            (3.0, 23.777_574_606_209),
        ],
    ),
];

#[test]
fn an_orbit_through_a_corner_of_its_curvature_has_a_rate() {
    for (profile, rates) in THROUGH_A_CORNER {
        let case = Case::new(profile, 0.0, 0.0, 12.0);
        for (ratio, finer) in rates {
            let beta = ratio * case.beta_c;
            let mut barrier = Barrier::line(profile);
            let plain = cold_ln_kappa(&mut barrier, &case.system(), beta).expect("plain");
            // The solver stops on the orbit and the determinant. The part of the unstable
            // mode comes on top, and at the corner it is far above the real error.
            let target = plain.bar - plain.unstable_bar.unwrap_or(0.0);
            assert!(target < 1e-4 && plain.bar < 2e-4, "{ratio}: {}", plain.bar);
            let error = (plain.log_kappa - finer).abs();
            assert!(error < plain.bar, "{ratio}: {error} {}", plain.bar);
            let rate = OwnOrbit::new(&mut barrier, &case.system(), beta, case.beta_c, &plain)
                .and_then(|orbit| orbit.uniform())
                .expect("uniform");
            assert_covers(&rate, case.exact(0.0, ratio), &format!("β/βc {ratio}"));
        }
    }
}

#[test]
#[ignore = "takes minutes: 18 orbits with a target of 1e-6"]
fn the_finer_rates_through_a_corner_are_reproduced() {
    for (profile, rates) in THROUGH_A_CORNER {
        let case = Case::new(profile, 0.0, 0.0, 12.0);
        for (ratio, finer) in rates {
            let options = ColdOptions {
                ln_kappa_target: 1e-6,
                ..ColdOptions::default()
            };
            let mut barrier = Barrier::line(profile);
            let beta = ratio * case.beta_c;
            let rate = cold_ln_kappa_with_options(&mut barrier, &case.system(), beta, options)
                .expect("finer");
            assert!(rate.bar < 1e-5, "{ratio}: {}", rate.bar);
            let apart = (rate.log_kappa - finer).abs();
            assert!(apart < 1e-7, "{ratio}: {apart}");
        }
    }
}

/// A Gaussian of 0.011 hartree and 0.6 bohr that falls faster on one side from a
/// tenth of its width on. Closer to the top it is symmetric to the last bit.
fn half_seamed(x: f64) -> [f64; 3] {
    let (height, width) = (0.011_028_326_529_536_201, 0.6);
    let s = x / width;
    let past = (s - 0.1).max(0.0);
    let slope = 2.0 * s + 3.0 * past * past;
    let g = height * (-s * s - past.powi(3)).exp();
    [
        g,
        -slope * g / width,
        (slope * slope - 2.0 - 6.0 * past) * g / (width * width),
    ]
}

/// The first orbit lies where the surface is symmetric to the last bit, and the
/// larger ones do not. A search that kept to symmetric paths would get close to
/// the temperature with paths that are no orbits of this surface, and give up.
#[test]
fn a_search_drops_a_reflection_that_the_surface_loses_further_out() {
    let case = Case::new(half_seamed, 0.0, 0.0, 12.0);
    for ratio in [1.755, 1.8, 1.88, 1.945, 2.03, 2.145] {
        let run = |curvature| {
            let options = ColdOptions {
                curvature,
                ..ColdOptions::default()
            };
            let mut line = Barrier::line(half_seamed);
            cold_ln_kappa_with_options(&mut line, &case.system(), ratio * case.beta_c, options)
                .unwrap_or_else(|error| panic!("{ratio}: {error}"))
        };
        let rate = run(ColdCurvature::Interpolated);
        let given_up = rate.carried_fallback.map(|fallback| fallback.reason);
        assert!(given_up.is_none(), "{ratio}: {given_up:?}");
        let direct = run(ColdCurvature::Surface);
        let apart = (rate.log_kappa - direct.log_kappa).abs();
        assert!(apart <= rate.bar + direct.bar, "{ratio}: {apart:e}");
    }
}

/// The same with a harmonic mode across the orbit, which leaves the rate as it
/// is. The two legs of the determinant then meet at a point that each reaches
/// with other rounding, and its two Hessians are no noise.
#[test]
fn a_mode_across_an_orbit_through_a_corner_leaves_its_rate() {
    for ratio in [1.22, 1.6] {
        for (direction, side) in [
            ([0.6, -0.8], 3.0),
            ([0.8, 0.6], 3.0),
            ([0.28, 0.96], 0.3),
            ([1.0, 0.0], 12.0),
        ] {
            assert_no_part_of_the_mode(ridge::<1>, ratio, direction, side);
        }
    }
}

/// Many other pieces of the orbit stand out beside this corner, which falls on
/// one of the time steps.
#[test]
fn a_strong_corner_on_a_time_step_is_no_noise() {
    assert_no_part_of_the_mode(ridge::<10>, 1.6, [0.6, -0.8], 6.0);
}

/// The barrier along `direction`, with a mode across it, has the rate of one
/// coordinate at `ratio` times `β_c`.
fn assert_no_part_of_the_mode(profile: Profile, ratio: f64, direction: [f64; 2], side: f64) {
    let mut case = Case::new(profile, 0.0, 0.0, 12.0);
    let beta = ratio * case.beta_c;
    let mut line = Barrier::line(profile);
    let alone = cold_ln_kappa(&mut line, &case.system(), beta).expect("one coordinate");
    case.masses = vec![case.masses[0]; 2];
    case.top = vec![0.0; 2];
    let mut barrier = Barrier {
        profile,
        direction: direction.to_vec(),
        side,
    };
    let place = format!("{ratio} {direction:?} {side}");
    let rate = cold_ln_kappa(&mut barrier, &case.system(), beta)
        .unwrap_or_else(|error| panic!("{place}: {error}"));
    assert!(rate.bar < 1e-4, "{place}: {}", rate.bar);
    let apart = (rate.log_kappa - alone.log_kappa).abs();
    assert!(apart < rate.bar + alone.bar, "{place}: {apart:e}");
}

/// The rate at `1.4 β_c`, and the products after its last refused table.
fn with_noise(profile: Profile, noise: f64, by_phase: bool) -> (Result<ColdRate, SiError>, usize) {
    let case = Case::new(profile, 0.0, 0.0, 12.0);
    let mut surface = Noisy {
        barrier: Barrier::line(profile),
        noise,
        by_phase,
        mixed: false,
        asked: 0,
    };
    let rate = cold_ln_kappa(&mut surface, &case.system(), 1.4 * case.beta_c);
    (rate, surface.asked)
}

/// Noise is no corner: its measurement ends the search for one, and the bar of
/// the rate holds it.
#[test]
fn noise_of_the_products_starts_no_search_for_a_corner() {
    for by_phase in [false, true] {
        let exact = with_noise(narrow, 0.0, by_phase).0.expect("quiet forces");
        let (noisy, asked) = with_noise(narrow, 5e-2, by_phase);
        let noisy = noisy.expect("noise within the limit");
        let error = (noisy.log_kappa - exact.log_kappa).abs();
        assert!(error < noisy.bar, "{by_phase}: {error:e} {:e}", noisy.bar);
        // A search for a corner takes the products of a whole grid.
        assert!(
            asked < 10,
            "{by_phase}: {asked} products after the noise was known"
        );
    }
}

/// Small noise does not hide a corner. The rate gives what the noise does as the
/// change with the products, and in its bar as well where the grid with the corner
/// as a node does not converge beside it.
#[test]
fn small_noise_of_the_products_does_not_hide_a_corner() {
    let quiet = with_noise(ridge::<10>, 0.0, false).0.expect("quiet corner");
    assert_eq!(quiet.product_change, Some(Ok(0.0)));
    for (noise, converges) in [(1e-5, true), (1e-4, false)] {
        let noisy = with_noise(ridge::<10>, noise, false)
            .0
            .expect("noisy corner");
        let change = (noisy.log_kappa - quiet.log_kappa).abs();
        let found = noisy.product_change.clone().expect("a second measurement");
        let measured = found.expect("no product fails");
        let place = format!("{noise:e}: {change:e} {:e} {measured:e}", noisy.bar);
        assert!(measured > 0.0, "{place}");
        if converges {
            assert!(change < noisy.bar + measured, "{place}");
        } else {
            assert!(change < noisy.bar, "{place}");
            assert!(noisy.bar > 2.0 * quiet.bar, "{place}");
        }
    }
}

/// The same corner where the determinant measures the noise with products of the
/// second way: it keeps its rate, and the bar holds the change.
#[test]
fn noise_from_a_second_way_to_the_products_does_not_hide_a_corner() {
    let run = |noise| with_noise(ridge::<10>, noise, true).0.expect("a corner");
    let quiet = run(0.0);
    for noise in [1e-5, 1e-4] {
        let noisy = run(noise);
        let change = (noisy.log_kappa - quiet.log_kappa).abs();
        let found = noisy.product_change.clone();
        let measured = found.map_or(0.0, |change| change.expect("no product fails"));
        let place = format!("{noise:e}: {change:e} {:e} {measured:e}", noisy.bar);
        assert!(change < noisy.bar + measured, "{place}");
        assert!(noisy.bar < 3e-3, "{place}");
    }
}

/// Products with different steps leave a table without a series, as a corner does,
/// or pass for noise. The row starts again with one step, so a search for the corner
/// is of no use, and neither is another form of the determinant.
#[test]
fn products_with_different_steps_start_no_search_for_a_corner() {
    let cases: [(Profile, f64, bool); 3] = [
        (ridge::<10>, 0.0, false),
        (narrow, 1e-2, false),
        (narrow, 1e-5, true),
    ];
    let both = |case| [(case, false), (case, true)];
    for ((profile, noise, strict), by_phase) in cases.into_iter().flat_map(both) {
        let case = Case::new(profile, 0.0, 0.0, 12.0);
        let mut surface = Noisy {
            barrier: Barrier::line(profile),
            noise,
            by_phase,
            mixed: true,
            asked: 0,
        };
        let mut options = ColdOptions::default();
        options.certify.strict = strict;
        let system = case.system();
        let beta = 1.4 * case.beta_c;
        let refused = cold_ln_kappa_with_options(&mut surface, &system, beta, options);
        let refusal = refused.expect_err("two steps").to_string();
        assert!(refusal.starts_with("sector_refusal:"), "{refusal}");
        assert_eq!(
            noise > 0.0,
            refusal.contains(":product_noise:"),
            "{refusal}"
        );
        assert_eq!(surface.asked, 0, "products after the shorter step");
        surface.noise = 0.0;
        cold_ln_kappa(&mut surface, &system, beta).expect("a rate with one step");
        assert!(surface.asked > 0);
    }
}

/// Next to the crossover the fit magnifies the noise of its orbits, and without
/// one of them it gives another rate.
#[test]
fn the_numerical_bar_holds_the_noise_of_the_orbits() {
    let case = Case::new(gaussian, 0.0, 0.0, 12.0);
    let system = case.system();
    let family = |noise: f64| {
        let mut surface = Noisy {
            barrier: Barrier::line(gaussian),
            noise,
            by_phase: false,
            mixed: false,
            asked: 0,
        };
        CrossoverFamily::new(&mut surface, &system, case.beta_c, ColdOptions::default)
            .expect("family")
    };
    let largest =
        |family: &CrossoverFamily| family.orbits.iter().map(|o| o.bar).fold(0.0, f64::max);
    let quiet = family(0.0);
    let mut above_the_limit_of_one_orbit = 0;
    for noise in [3e-4, 1e-3, 2e-3, 3e-3] {
        let noisy = family(noise);
        assert_eq!(noisy.orbits.len(), 4, "{noise:e}: {:?}", noisy.refused);
        above_the_limit_of_one_orbit += usize::from(largest(&noisy) > 1.01e-2);
        for ratio in [0.6, 0.8, 0.95, 1.0, 1.05, 1.15] {
            let at =
                |family: &CrossoverFamily| family.uniform(ratio * case.beta_c).expect("uniform");
            let (rate, known) = (at(&noisy), at(&quiet));
            let error = (rate.ln_kappa - known.ln_kappa).abs();
            let bar = rate.bar.numerical;
            assert!(error <= bar, "{noise:e}, β/βc {ratio}: {error:e} {bar:e}");
            assert!(bar >= largest(&noisy));
            assert!(known.bar.numerical <= 1.5 * largest(&quiet));
            if ratio == 1.0 {
                let nearest = noisy.orbits[0].bar;
                assert!(bar > 3.0 * nearest, "{noise:e}: {bar:e} {nearest:e}");
            }
        }
    }
    assert!(above_the_limit_of_one_orbit > 0);
}

/// The search with interpolated Hessians ends on an orbit with other noise. Where
/// that is large, the quieter of two searches counts. The direct search leaves an
/// orbit out whose noise is above the limit, and the numerical bar of the rate
/// holds the rest.
#[test]
fn a_noisy_orbit_has_no_more_noise_than_the_direct_search_leaves() {
    let case = Case::new(gaussian, 0.0, 0.0, 12.0);
    let system = case.system();
    let family = |curvature: ColdCurvature, ln_kappa_target: f64, noise: f64| {
        let mut surface = Noisy {
            barrier: Barrier::line(gaussian),
            noise,
            by_phase: false,
            mixed: false,
            asked: 0,
        };
        let options = || ColdOptions {
            curvature,
            ln_kappa_target,
            ..ColdOptions::default()
        };
        CrossoverFamily::new(&mut surface, &system, case.beta_c, options)
            .unwrap_or_else(|error| panic!("{curvature:?} {noise:e}: {error}"))
    };
    let quiet = family(ColdCurvature::Surface, 1e-4, 0.0);
    let noises = [3e-3, 4e-3, 5e-3, 6e-3, 8e-3];
    for (target, noise) in [1e-4, 1e-2]
        .into_iter()
        .flat_map(|target| noises.map(|noise| (target, noise)))
    {
        let [direct, kept] = [ColdCurvature::Surface, ColdCurvature::Interpolated]
            .map(|curvature| family(curvature, target, noise));
        assert_eq!(kept.orbits.len(), 4, "{noise:e}: {:?}", kept.refused);
        for found in [&direct, &kept] {
            assert_eq!(found.orbits.len() + found.refused.len(), 4, "{noise:e}");
            for (ratio, reason) in &found.refused {
                let reason = reason.to_string();
                let noisy = reason.starts_with("sector_refusal:product_noise:");
                assert!(noisy, "{noise:e}, β/βc {ratio}: {reason}");
            }
            for ratio in [0.6, 0.8, 0.95, 1.0, 1.05, 1.15] {
                let at = |family: &CrossoverFamily| {
                    family.uniform(ratio * case.beta_c).expect("uniform")
                };
                let (rate, known) = (at(found), at(&quiet));
                let error = (rate.ln_kappa - known.ln_kappa).abs();
                let bar = rate.bar.numerical;
                assert!(
                    error <= bar,
                    "{noise:e} at {target:e}, β/βc {ratio}: {error:e} {bar:e}"
                );
            }
        }
        for orbit in &kept.orbits {
            let direct = (direct.orbits.iter()).find(|other| other.ratio == orbit.ratio);
            let Some(direct) = direct else {
                continue;
            };
            // The orbit has up to half the target of the bar, besides the noise.
            assert!(
                orbit.bar <= direct.bar.max(3.01e-2 + 0.5 * target),
                "{noise:e} at {target:e}: {:e} {:e}",
                orbit.bar,
                direct.bar
            );
        }
    }
}

#[test]
fn a_third_derivative_that_jumps_at_the_top_leaves_a_rate_on_both_sides() {
    let mut case = Case::new(ridge::<1>, 0.0, 0.0, 12.0);
    let family = case.family().expect("family");
    for ratio in [0.3, 0.5, 0.7, 0.9, 1.0, 1.1, 1.2] {
        let rate = family.uniform(ratio * case.beta_c).expect("uniform");
        assert_covers(&rate, case.exact(0.0, ratio), &format!("β/βc {ratio}"));
    }
}

#[test]
fn the_rate_has_no_step_at_the_crossover() {
    let mut case = Case::new(uphill, 0.125_f64.atanh(), 0.5, 12.0);
    let family = case.family().expect("family");
    let at = |ratio: f64| {
        family
            .uniform(ratio * case.beta_c)
            .expect("uniform")
            .ln_kappa
    };
    let center = at(1.0);
    for step in [1e-3, 1e-6, 1e-9, 1e-12] {
        assert!(
            (at(1.0 + step) - center).abs() < 5.0 * step + 1e-9,
            "{step}"
        );
        assert!(
            (at(1.0 - step) - center).abs() < 5.0 * step + 1e-9,
            "{step}"
        );
    }
}

/// `exp(-x² - |x|³)`. The third derivative jumps at the top, so the curvature
/// along an orbit has a corner in the middle of its half period.
fn cornered(x: f64) -> [f64; 3] {
    let slope = 2.0 * x + 3.0 * x * x.abs();
    let g = (-x * x - x.abs().powi(3)).exp();
    [g, -slope * g, (slope * slope - 2.0 - 6.0 * x.abs()) * g]
}

#[test]
fn the_bar_of_the_even_grid_covers_a_corner_of_the_curvature() {
    let case = Case::new(cornered, 0.0, 0.0, 12.0);
    // The references are from the sector determinant with the corner as a node
    // of every time grid, which keeps its series in the time step.
    for (ratio, reference) in [(1.6, -0.41740685), (2.0, -0.71947992), (2.6, -1.03609438)] {
        let hill = spectral_instanton::HillOptions::default()
            .with_interpolation(true)
            .with_ln_kappa_target(Some(5e-5))
            .expect("target");
        let rate = spectral_instanton::uniform_ln_kappa_refined_with(
            &mut Barrier::line(cornered),
            &case.system(),
            1.0 / (KB_DEFAULT * ratio * case.beta_c),
            0,
            None,
            &spectral_instanton::OrbitOptions::default(),
            &hill,
            |_, _| Ok(()),
        )
        .expect("rate");
        let error = (rate.log_det - reference).abs();
        assert!(error <= rate.bar, "{ratio}: {error} {}", rate.bar);
        assert!(rate.bar < 3e-4, "{ratio}: {}", rate.bar);
    }
}

#[test]
fn an_uncoupled_mode_does_not_change_the_rate() {
    let mut line = Case::new(uphill, 0.125_f64.atanh(), 0.5, 12.0);
    let mut plane = Case::new(uphill, 0.125_f64.atanh(), 0.5, 12.0);
    let along = 0.125_f64.atanh();
    plane.barrier.direction = vec![0.6, 0.8];
    plane.barrier.side = 3.0;
    plane.top = vec![0.6 * along, 0.8 * along];
    plane.masses = vec![line.masses[0]; 2];
    let one = line.family().expect("line");
    let two = plane.family().expect("plane");
    for ratio in [0.6, 1.0, 1.2] {
        let beta = ratio * line.beta_c;
        let (one, two) = (
            one.uniform(beta).expect("line").ln_kappa,
            two.uniform(beta).expect("plane").ln_kappa,
        );
        assert!((one - two).abs() < 1e-3, "{ratio}: {one} against {two}");
    }
}

#[test]
fn a_barrier_that_narrows_too_fast_is_refused_above_the_crossover() {
    let mut case = Case::new(narrow, 0.0, 0.0, 12.0);
    let refusal = match case.family() {
        Ok(family) => family
            .uniform(0.7 * case.beta_c)
            .expect_err("no value is supported here"),
        Err(error) => error,
    };
    assert!(!refusal.to_string().is_empty());
}

/// Orbits closer to the crossover give the same rate as the usual ones where
/// both fix it, and refuse a barrier that narrows too fast as those do. The mode
/// is stiffer along the orbit, and its zero-point energy lowers the barrier.
#[test]
fn closer_orbits_agree_with_the_usual_ones_and_refuse_the_same_barrier() {
    let beta_c = 12.0;
    let surface = Stiffer::new(beta_c, 30.0, 2.0);
    let lower = Eckart {
        barrier: 1.0 - 0.5 * surface.drop,
        width: 1.0,
        mass: surface.mass,
    };
    let [usual, closer] = surface.families(beta_c);
    assert_eq!(closer.orbits[2..], usual.orbits[..2]);
    for ratio in [0.5, 0.7, 0.9, 1.1] {
        let exact = exact_eckart_rate(&lower, 1.0 / (KB_DEFAULT * ratio * beta_c))
            .expect("exact rate")
            .log_kappa;
        let [near, far] = [&closer, &usual].map(|family| {
            let rate = family.uniform(ratio * beta_c).expect("uniform");
            assert_covers(&rate, exact, &format!("β/βc {ratio}"));
            rate.ln_kappa
        });
        assert!((near - far).abs() < 1.0e-3, "{near} and {far}");
    }

    let mut case = Case::new(narrow, 0.0, 0.0, 12.0);
    let mut barrier = Barrier {
        profile: case.barrier.profile,
        direction: case.barrier.direction.clone(),
        side: case.barrier.side,
    };
    let known = case
        .family()
        .map(|family| family.orbits)
        .unwrap_or_default();
    let refusal = CrossoverFamily::closer(
        &mut barrier,
        &case.system(),
        case.beta_c,
        ColdOptions::default,
        &known,
    )
    .and_then(|family| family.uniform(0.7 * case.beta_c));
    assert!(refusal.is_err());
}

/// Exact `ln κ` of [`Stiffer`] from two-dimensional scattering, as `(β_c, far β_c,
/// drop β_c)` with the values at `β/β_c` = 0.5, 0.7, 0.9, 1 and 1.1.
const STIFFER: [([f64; 3], [f64; 5]); 5] = [
    ([12.0, 17.6, 8.6], [0.298, 0.557, 0.894, 1.096, 1.320]),
    ([12.0, 30.0, 8.6], [0.310, 0.568, 0.908, 1.111, 1.337]),
    ([20.0, 30.0, 8.6], [0.359, 0.700, 1.188, 1.502, 1.871]),
    ([12.0, 30.0, 5.4], [0.365, 0.680, 1.104, 1.360, 1.649]),
    ([12.0, 30.0, 2.0], [0.425, 0.803, 1.322, 1.642, 2.007]),
];

#[test]
fn the_bar_covers_a_mode_that_is_much_stiffer_along_the_orbit() {
    for ([beta_c, far, drop], exact) in STIFFER {
        let [usual, _] = Stiffer::new(beta_c, far, drop).families(beta_c);
        for (ratio, exact) in [0.5, 0.7, 0.9, 1.0, 1.1].into_iter().zip(exact) {
            let rate = usual.uniform(ratio * beta_c).expect("uniform");
            let place = format!("opacity {beta_c}, far {far}, drop {drop}, β/βc {ratio}");
            assert_covers(&rate, exact, &place);
            assert!(rate.bar.total() < 1.0, "{place}: {:?}", rate.bar);
        }
    }
}

#[test]
fn a_mode_that_takes_most_of_the_barrier_away_is_refused_by_name() {
    let beta_c = 12.0;
    for family in Stiffer::new(beta_c, 17.6, 8.6).families(beta_c) {
        for refusal in [
            family.uniform(beta_c / 3.0).expect_err("uniform"),
            family.bounded(beta_c / 3.0).expect_err("bounded"),
        ] {
            assert!(
                refusal.to_string().contains("stiffer along the orbits"),
                "{refusal}"
            );
        }
    }
}

/// The same below the crossover, where a row has its own orbit, as `β/β_c` and
/// `ln κ`.
const STIFFER_BELOW: [([f64; 3], [[f64; 2]; 4]); 4] = [
    (
        [20.0, 30.0, 8.6],
        [[1.1, 1.871], [1.22, 2.399], [1.35, 3.090], [1.49, 3.987]],
    ),
    (
        [40.0, 30.0, 8.6],
        [[1.1, 2.640], [1.22, 3.687], [1.35, 5.243], [1.49, 7.431]],
    ),
    (
        [30.0, 30.0, 14.0],
        [[1.11, 2.011], [1.22, 2.594], [1.35, 3.468], [1.49, 4.670]],
    ),
    (
        [40.0, 36.0, 16.0],
        [[1.11, 2.273], [1.22, 3.024], [1.35, 4.216], [1.49, 5.928]],
    ),
];

#[test]
fn the_bar_of_one_orbit_covers_a_mode_that_is_stiffer_along_it() {
    let mut shares = vec![];
    for ([beta_c, far, drop], exact) in STIFFER_BELOW {
        for [ratio, exact] in exact {
            let rate = Stiffer::new(beta_c, far, drop).alone(beta_c, ratio);
            let place = format!("opacity {beta_c}, far {far}, drop {drop}, β/βc {ratio}");
            assert_covers(&rate, exact, &place);
            assert!(rate.bar.total() < 0.9, "{place}: {:?}", rate.bar);
            assert!(rate.bar.zero_point_push > 0.0, "{place}: {:?}", rate.bar);
            shares.push(rate.zero_point_push);
        }
    }
    // The integral over the energies has the term by itself.
    assert!(shares.iter().all(|share| *share > 0.0), "{shares:?}");
    assert!(shares[11] > 0.3, "{shares:?}");
}

/// Below two thirds of the crossover temperature the orbit that runs three times
/// counts as well. The exact values at `β/β_c` 1.6, 1.8 and 2.1 are from
/// scattering in both coordinates.
#[test]
fn the_bar_covers_a_stiffer_mode_where_an_orbit_runs_three_times() {
    for (drop, exact) in [
        (2.0, [4.556, 5.900, 8.185]),
        (5.4, [3.629, 4.674, 6.472]),
        (8.6, [2.848, 3.637, 5.004]),
    ] {
        for (ratio, exact) in [1.6, 1.8, 2.1].into_iter().zip(exact) {
            let rate = Stiffer::new(12.0, 30.0, drop).alone(12.0, ratio);
            assert_covers(&rate, exact, &format!("drop {drop}, β/βc {ratio}"));
            assert!(rate.bar.total() < 1.0, "{drop}, {ratio}: {:?}", rate.bar);
        }
    }
}

/// Where the orbit of the temperature is refused, the four orbits stand in for
/// it. Two forms of the rate cross here, and the push must stay in the bar.
#[test]
fn the_bar_of_the_usual_orbits_keeps_the_push_where_an_orbit_runs_three_times() {
    let (beta_c, far, drop) = (12.0, 30.0, 10.0);
    let [usual, _] = Stiffer::new(beta_c, far, drop).families(beta_c);
    for ratio in [1.65, 1.75, 1.85] {
        let family = usual.uniform(ratio * beta_c).expect("uniform");
        let alone = Stiffer::new(beta_c, far, drop).alone(beta_c, ratio);
        let [push, own] = [&family, &alone].map(|rate| rate.bar.zero_point_push);
        assert!(
            (family.ln_kappa - alone.ln_kappa).abs() < 1e-3,
            "β/βc {ratio}: {} against {}",
            family.ln_kappa,
            alone.ln_kappa
        );
        assert!(
            (push - own).abs() < 1e-3,
            "β/βc {ratio}: {push} against {own}"
        );
    }
}

/// The term is not zero where it starts. What it changes there is small against
/// the bar.
#[test]
fn the_orbit_that_runs_three_times_starts_with_a_small_step() {
    for drop in [0.0, 5.4, 8.6] {
        let [before, after] =
            [1.4999, 1.5001].map(|ratio| Stiffer::new(12.0, 30.0, drop).alone(12.0, ratio));
        let step = after.ln_kappa - before.ln_kappa;
        assert!(step.abs() < 0.1 * after.bar.total(), "{drop}: {step}");
        let wider = after.bar.total() - before.bar.total();
        assert!(wider.abs() < 0.01, "{drop}: {wider}");
    }
}

/// A mode that hardly stiffens leaves the rate where it is without one.
#[test]
fn the_orbit_that_runs_three_times_has_no_step_in_the_stiffening() {
    for ratio in [1.6, 2.1, 3.2] {
        let [without, with] =
            [0.0, 1e-3].map(|drop| Stiffer::new(12.0, 30.0, drop).alone(12.0, ratio).ln_kappa);
        assert!((with - without).abs() < 2e-3, "{ratio}: {with} {without}");
    }
}

/// The zero-point energy has nothing to push where the mode keeps its frequency.
#[test]
fn a_mode_that_keeps_its_frequency_adds_nothing_to_the_bar_of_the_push() {
    for ratio in [1.11, 1.49, 2.5] {
        let rate = Stiffer::new(20.0, 30.0, 0.0).alone(20.0, ratio);
        assert!(rate.zero_point_push.abs() < 1e-6, "{ratio}: {rate:?}");
        assert!(rate.bar.zero_point_push < 1e-6, "{ratio}: {:?}", rate.bar);
    }
}

#[test]
fn the_rate_of_one_orbit_has_no_step_where_its_mode_stiffens() {
    let mut last: Option<CrossoverRate> = None;
    for step in 0..100 {
        let ratio = 1.22 + 0.009 * f64::from(step);
        let next = Stiffer::new(30.0, 30.0, 14.0).alone(30.0, ratio);
        if let Some(last) = last {
            let step = next.ln_kappa - last.ln_kappa;
            assert!((0.0..0.25).contains(&step), "{ratio}: {step}");
            let wider = next.bar.total() - last.bar.total();
            assert!(wider.abs() < 0.1, "{ratio}: {wider}");
        }
        last = Some(next);
    }
}

/// The four orbits give the rate down to `β/β_c` = 1.22, and the orbit of the
/// temperature from there on.
#[test]
fn the_usual_orbits_hand_over_to_the_orbit_of_the_temperature_without_a_step() {
    let mild = [12.0, 30.0, 2.0];
    for [beta_c, far, drop] in STIFFER_BELOW
        .map(|(model, _)| model)
        .into_iter()
        .chain([mild])
    {
        let [usual, _] = Stiffer::new(beta_c, far, drop).families(beta_c);
        let at = CrossoverFamily::OWN_ORBIT_FROM;
        let before = usual.uniform((at - 1e-3) * beta_c).expect("uniform");
        let after = Stiffer::new(beta_c, far, drop).alone(beta_c, at + 1e-3);
        let step = after.ln_kappa - before.ln_kappa;
        assert!(
            (0.0..0.03).contains(&step),
            "opacity {beta_c}, drop {drop}: {step}"
        );
    }
}

/// Also where the orbit at 1.22 comes back with a ratio that is rounded.
#[test]
fn both_families_meet_the_orbit_of_the_temperature() {
    let at = CrossoverFamily::OWN_ORBIT_FROM;
    for beta_c in [13.8, 29.0, 30.0] {
        let own = Stiffer::new(beta_c, 30.0, 14.0).alone(beta_c, at).ln_kappa;
        for family in Stiffer::new(beta_c, 30.0, 14.0).families(beta_c) {
            let near = family.uniform((at - 1e-9) * beta_c).expect("uniform");
            assert!(
                (near.ln_kappa - own).abs() < 1e-6,
                "{beta_c}: {near:?} {own}"
            );
        }
    }
}

/// The integral over the energies takes over gradually.
#[test]
fn the_rate_of_a_stiffening_mode_has_no_step_in_the_temperature() {
    let beta_c = 12.0;
    let [usual, _] = Stiffer::new(beta_c, 17.6, 7.0).families(beta_c);
    let mut last: Option<f64> = None;
    for step in 0..400 {
        let ratio = 0.5 + 0.0025 * f64::from(step);
        let next = usual.uniform(ratio * beta_c).ok().map(|rate| rate.ln_kappa);
        if let (Some(last), Some(next)) = (last, next) {
            assert!((next - last).abs() < 0.03, "{ratio}: {last} to {next}");
        }
        last = next;
    }
}

#[test]
fn the_integral_over_the_energies_covers_a_narrow_barrier_or_refuses_it() {
    for opacity in [12.0, 24.0] {
        for profile in [narrowing as Profile, gaussian] {
            let mut case = Case::new(profile, 0.0, 0.0, opacity);
            let family = case.family().expect("orbits");
            for ratio in [0.3, 0.5, 0.7, 0.9, 1.0, 1.1, 1.3] {
                let place = format!("opacity {opacity}, β/βc {ratio}");
                match family.bounded(ratio * case.beta_c) {
                    Ok(rate) => assert_covers(&rate, case.exact(0.0, ratio), &place),
                    Err(refusal) => assert!(ratio < 0.8, "{place}: {refusal}"),
                }
            }
        }
        let mut case = Case::new(narrow, 0.0, 0.0, opacity);
        let family = case.family().expect("orbits");
        for ratio in [0.3, 0.7, 1.0, 1.3] {
            assert!(family.bounded(ratio * case.beta_c).is_err(), "{ratio}");
        }
    }
}

#[test]
fn an_orbit_whose_determinant_stalls_is_not_solved_again() {
    let case = Case::new(seamed, 0.0, 0.0, 12.0);
    let solves = std::cell::Cell::new(0);
    let refusal = CrossoverFamily::new(
        &mut Barrier::line(seamed),
        &case.system(),
        case.beta_c,
        || {
            solves.set(solves.get() + 1);
            ColdOptions {
                curvature: ColdCurvature::Surface,
                ..ColdOptions::default()
            }
        },
    )
    .expect_err("the curvature has corners between the time steps");
    assert!(refusal.to_string().contains("stalled"), "{refusal}");
    // Three orbits are the fewest that give a family, so two refusals end it. The orbit between
    // them has a rate, with what the corners leave open in its bar.
    let found = "only 1 of 4 orbits below the crossover were found";
    assert!(refusal.to_string().contains(found), "{refusal}");
    assert_eq!(solves.get(), 3, "{refusal}");
}

/// The curvature of a `production` run cannot be certified, so the second try
/// takes that of the surface. Its refusal does not replace the first one.
#[test]
fn an_orbit_that_is_solved_twice_is_refused_for_its_first_reason() {
    let parabola: Profile = |x| [1.0 - 0.5 * x * x, -x, -1.0];
    let case = Case::new(parabola, 0.0, 0.0, 12.0);
    let options = || ColdOptions {
        curvature: ColdCurvature::Interpolated,
        ..ColdOptions::default()
    };
    let mut barrier = Barrier::line(parabola);
    let refusal = CrossoverFamily::new(&mut barrier, &case.system(), case.beta_c, options)
        .expect_err("a parabola has no orbit")
        .to_string();
    for ratio in [1.22, 1.36, 1.6, 2.0] {
        let beta = ratio * case.beta_c;
        let first = cold_ln_kappa_with_options(&mut barrier, &case.system(), beta, options())
            .expect_err("a parabola has no orbit")
            .to_string();
        assert!(
            refusal.contains(&first),
            "{ratio}: {first} not in {refusal}"
        );
    }
    assert!(!refusal.contains("strict"), "{refusal}");
}

/// Counts what a surface is asked for: geometries and products.
struct Counted<P> {
    surface: P,
    calls: usize,
}

impl<P: Pes> Pes for Counted<P> {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        self.calls += count;
        self.surface.evaluate(points, count, width, order)
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        self.calls += 1;
        self.surface.product(x, v)
    }
}

/// The families of both searches and their calls. The first marches to each
/// orbit from the saddle, the second starts each from the one before.
fn both_searches<P: Pes>(
    surface: P,
    system: &ColdSystem<'_>,
    beta_c: f64,
    closer: bool,
) -> [(Result<CrossoverFamily, SiError>, usize); 2] {
    let mut counted = Counted { surface, calls: 0 };
    [ColdCurvature::Surface, ColdCurvature::Interpolated].map(|curvature| {
        counted.calls = 0;
        let options = || ColdOptions {
            curvature,
            ..ColdOptions::default()
        };
        let family = if closer {
            CrossoverFamily::closer(&mut counted, system, beta_c, options, &[])
        } else {
            CrossoverFamily::new(&mut counted, system, beta_c, options)
        };
        (family, counted.calls)
    })
}

/// `β/β_c` of the rates that two searches must give alike.
const RATIOS: [f64; 10] = [0.55, 0.7, 0.9, 0.997, 1.0, 1.003, 1.1, 1.2, 1.3, 1.6];

/// Every rate of the second search next to that of the first and, where there
/// is one, the exact rate.
fn assert_same_rates(
    [(march, many), (ladder, few)]: [(Result<CrossoverFamily, SiError>, usize); 2],
    beta_c: f64,
    exact: impl Fn(f64) -> Option<f64>,
    name: &str,
) {
    let march = march.unwrap_or_else(|error| panic!("{name}: {error}"));
    let ladder = ladder.unwrap_or_else(|error| panic!("{name}: {error}"));
    println!("{name}: {many} calls, {few} calls");
    for (a, b) in march.orbits.iter().zip(&ladder.orbits) {
        println!(
            "  orbit {:.2}: {:.8} {:.2e}",
            a.ratio,
            a.ln_kappa,
            b.ln_kappa - a.ln_kappa
        );
        assert_eq!(a.ratio, b.ratio, "{name}");
        assert!(
            (a.ln_kappa - b.ln_kappa).abs() <= a.bar + b.bar,
            "{name}, orbit {}: {} {}",
            a.ratio,
            a.ln_kappa,
            b.ln_kappa
        );
    }
    for ratio in RATIOS {
        let beta = ratio * beta_c;
        let (a, b) = match (march.uniform(beta), ladder.uniform(beta)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(_), Err(_)) => continue,
            (a, b) => panic!("{name}, β/βc {ratio}: {a:?} {b:?}"),
        };
        let bar = a.bar.total();
        let exact = exact(ratio);
        let error = |value: f64| exact.map_or(f64::NAN, |exact| (value - exact).abs() / bar);
        println!(
            "  {ratio}: {:.6} moved {:.4} bar {:.4} error {:.4} {:.4}",
            a.ln_kappa,
            (a.ln_kappa - b.ln_kappa) / bar,
            b.bar.total() / bar,
            error(a.ln_kappa),
            error(b.ln_kappa)
        );
        assert!(
            (a.ln_kappa - b.ln_kappa).abs() <= 0.02 * bar,
            "{name}, β/βc {ratio}"
        );
        if exact.is_some() {
            assert!(
                error(b.ln_kappa) <= error(a.ln_kappa) + 0.02,
                "{name}, β/βc {ratio}"
            );
            assert!(
                error(a.ln_kappa) > 1.0 || error(b.ln_kappa) * bar <= b.bar.total(),
                "{name}, β/βc {ratio}"
            );
        }
    }
    // The corner at the top of the ridge sends its orbits back to the old search.
    let least = if name.starts_with("ridge") { 1 } else { 2 };
    assert!(least * few < many, "{name}: {few} of {many} calls");
}

fn eckart(x: f64) -> [f64; 3] {
    let t = x.tanh();
    let s = 1.0 - t * t;
    [s, -2.0 * t * s, s * (6.0 * t * t - 2.0)]
}

#[test]
fn orbits_that_start_from_each_other_give_the_same_rates() {
    let cases: [(&str, Profile, f64, f64, f64); 8] = [
        ("Eckart 6", eckart, 0.0, 0.0, 6.0),
        ("Eckart 12", eckart, 0.0, 0.0, 12.0),
        ("Eckart 24", eckart, 0.0, 0.0, 24.0),
        ("Gaussian", gaussian, 0.0, 0.0, 12.0),
        ("uphill", uphill, 0.125_f64.atanh(), 0.5, 12.0),
        ("narrowing 12", narrowing, 0.0, 0.0, 12.0),
        ("narrowing 24", narrowing, 0.0, 0.0, 24.0),
        ("ridge 0.1", ridge::<1>, 0.0, 0.0, 12.0),
    ];
    for (name, profile, top, asymptote, opacity) in cases {
        let case = Case::new(profile, top, asymptote, opacity);
        for closer in [false, true] {
            let searches =
                both_searches(Barrier::line(profile), &case.system(), case.beta_c, closer);
            let exact = |ratio| Some(case.exact(asymptote, ratio));
            assert_same_rates(searches, case.beta_c, exact, &format!("{name} {closer}"));
        }
    }
}

#[test]
fn orbits_that_start_from_each_other_follow_a_mode_that_stiffens() {
    let beta_c = 12.0;
    for (far, drop) in [(6.0, 0.0), (8.0, 2.0), (12.0, 4.0)] {
        let model = Stiffer::new(beta_c, far, drop);
        let masses = [model.mass; 2];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[0.0; 2],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let searches = both_searches(model, &system, beta_c, false);
        assert_same_rates(searches, beta_c, |_| None, &format!("{far} less {drop}"));
    }
}
