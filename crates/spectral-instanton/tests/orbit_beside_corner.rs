//! An orbit whose forces have a kink between the points of the search, beside a
//! vibration across the path that is almost unstable.

use spectral_instanton::{
    cold_ln_kappa_with_options, ColdCurvature, ColdOptions, ColdRate, ColdSystem, Pes, PesDeriv,
    SiError, KB_DEFAULT,
};

const PI: f64 = std::f64::consts::PI;
const MASS: f64 = 1822.8885;
const HEIGHT: f64 = 12.0 * KB_DEFAULT * 300.0;

/// Slope of a direction of [`Ridge`] towards the path.
const LEAN: f64 = 0.2;

/// A sech² barrier with crossover at 300 K along `x`. The curvature across it is
/// `stiffness` up to `corner` and has the slope `bend` from there on. The orbit
/// stays on `y = 0`.
struct Ridge {
    stiffness: f64,
    corner: f64,
    bend: f64,
    /// Largest error of a component of the forces, and the draw of it.
    noise: (f64, u64),
    /// How many geometries each call asked for.
    calls: Vec<usize>,
}

impl Ridge {
    fn new(stiffness: f64, corner: f64, bend: f64) -> Self {
        Self {
            stiffness,
            corner,
            bend,
            noise: (0.0, 0),
            calls: vec![],
        }
    }

    fn at(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 4]) {
        // The surface has the unit of mass with more digits.
        let width = (2.0 * HEIGHT / 1822.888_486_209).sqrt() / (2.0 * PI * KB_DEFAULT * 300.0);
        let (top, slope) = (HEIGHT / (x / width).cosh().powi(2), (x / width).tanh());
        let mut energy = top + 0.5 * self.stiffness * y * y + 20.0 * y.powi(4);
        let mut gradient = [
            -2.0 * top * slope / width,
            self.stiffness * y + 80.0 * y.powi(3),
        ];
        let mut hessian = [
            top * (6.0 * slope * slope - 2.0) / (width * width),
            0.0,
            0.0,
            self.stiffness + 240.0 * y * y,
        ];
        let across = (1.0 - LEAN * LEAN).sqrt();
        let strength = self.bend / (2.0 * across * across * LEAN);
        for n in [[LEAN, across], [LEAN, -across]] {
            let past = (n[0] * (x - self.corner) + n[1] * y).max(0.0);
            energy += strength * past.powi(3) / 6.0;
            for a in 0..2 {
                gradient[a] += 0.5 * strength * past * past * n[a];
                for b in 0..2 {
                    hessian[2 * a + b] += strength * past * n[a] * n[b];
                }
            }
        }
        (energy, gradient, hessian)
    }

    /// The error of the force along `axis`, another one at each geometry.
    fn error(&self, x: &[f64], axis: u64) -> f64 {
        let (size, draw) = self.noise;
        let mut state = x
            .iter()
            .fold(axis + 3 * draw, |state, x| mixed(state ^ x.to_bits()));
        state = mixed(state);
        size * (2.0 * (state >> 11) as f64 / (1u64 << 53) as f64 - 1.0)
    }

    fn rate(&mut self, kelvin: f64, curvature: ColdCurvature) -> ColdRate {
        self.try_rate(kelvin, curvature).expect("a rate")
    }

    fn try_rate(&mut self, kelvin: f64, curvature: ColdCurvature) -> Result<ColdRate, SiError> {
        let system = ColdSystem {
            masses: &[MASS; 2],
            x_ts: &[0.0; 2],
            e_ts: HEIGHT,
            molecule: false,
            periodic: false,
        };
        let options = ColdOptions {
            curvature,
            ..ColdOptions::default()
        };
        cold_ln_kappa_with_options(self, &system, 1.0 / (KB_DEFAULT * kelvin), options)
    }
}

/// The output of SplitMix64 for `state`.
fn mixed(state: u64) -> u64 {
    let mut z = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl Pes for Ridge {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        self.calls.push(count);
        let (mut energy, mut gradient, mut hessian) = (vec![], vec![], vec![]);
        for x in points.chunks_exact(width).take(count) {
            let (value, slope, bend) = self.at(x[0], x[1]);
            energy.push(value);
            gradient.extend((0..2).map(|a| slope[a] + self.error(x, a as u64)));
            hessian.extend(bend);
        }
        PesDeriv {
            energy,
            gradient: (order > 0).then_some(gradient),
            hessian: (order > 1).then_some(hessian),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let (_, _, bend) = self.at(x[0], x[1]);
        Ok(bend
            .chunks_exact(2)
            .map(|row| row[0] * v[0] + row[1] * v[1])
            .collect())
    }
}

/// `V = h exp(−u² − c p² / (1 + r p²))` with `u = x/l` and `p = max(u − a, 0)`,
/// whose curvature jumps at `u = a`, and an even vibration across the path. With
/// `noise` each force is off by up to that much, by an amount that depends on the
/// point alone.
struct Jump {
    height: f64,
    width: f64,
    strength: f64,
    /// `r`, by which the wall behind the corner levels off.
    levels: f64,
    corner: f64,
    noise: f64,
}

impl Pes for Jump {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        let (mut energy, mut gradient, mut hessian) = (vec![], vec![], vec![]);
        for x in points.chunks_exact(width).take(count) {
            let (value, slope, bend) = self.at(x[0], x[1]);
            let off = (x[0].to_bits() ^ x[1].to_bits().rotate_left(17))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                >> 11;
            let off = self.noise * (off as f64 / (1_u64 << 52) as f64 - 1.0);
            energy.push(value);
            gradient.extend([slope[0] + off, slope[1]]);
            hessian.extend(bend);
        }
        PesDeriv {
            energy,
            gradient: (order > 0).then_some(gradient),
            hessian: (order > 1).then_some(hessian),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let (_, _, bend) = self.at(x[0], x[1]);
        Ok(vec![bend[0] * v[0], bend[3] * v[1]])
    }
}

impl Jump {
    fn at(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 4]) {
        let u = x / self.width;
        let past = (u - self.corner).max(0.0);
        let square = past * past;
        let level = 1.0 + self.levels * square;
        let top = self.height * (-u * u - self.strength * square / level).exp();
        let slope = 2.0 * (u + self.strength * past / level.powi(2));
        let mut bend = 2.0;
        if past > 0.0 {
            bend += self.strength * (2.0 - 6.0 * self.levels * square) / level.powi(3);
        }
        (
            top + 0.025 * y * y,
            [-top * slope / self.width, 0.05 * y],
            [
                top * (slope * slope - bend) / (self.width * self.width),
                0.0,
                0.0,
                0.05,
            ],
        )
    }

    fn rate(&mut self, beta: f64) -> ColdRate {
        let system = ColdSystem {
            masses: &[1.008 * 1822.888_486; 2],
            x_ts: &[0.0; 2],
            e_ts: self.height,
            molecule: false,
            periodic: false,
        };
        cold_ln_kappa_with_options(self, &system, beta, ColdOptions::default()).expect("a rate")
    }
}

/// The turning points are at most 0.8 percent of the way past the corner. `ln κ`
/// comes from the integrals between the turning points with 30 digits. It was off
/// by 9.6e-4 with a bar of 1.1e-4 in the first row, where the changes between more
/// and more points were taken for noise. In the next three the forces between
/// the points have to be taken on the path of the corrected orbit, and in the two after
/// those the orbit needs twice the cosines. In the last three it moves so far with
/// them that the forces between the points have to be taken again.
#[test]
fn a_turning_point_just_past_a_corner_keeps_the_bar() {
    for (height, width, strength, levels, corner, beta, expected) in [
        (
            0.011028326529536201,
            0.6,
            3.0,
            0.0,
            0.7,
            1306.5951772878368,
            3.0541357911791374,
        ),
        (
            0.007377268909423079,
            0.620852926471713,
            4.950635501606047,
            0.0,
            0.6866973517237323,
            1641.9684896924591,
            2.9315821709815424,
        ),
        (
            0.007377268909423079,
            0.620852926471713,
            4.950635501606047,
            0.0,
            0.6866973517237323,
            1642.4610802393668,
            2.999423803804996,
        ),
        (
            0.017938692178643464,
            0.8581879669472143,
            3.907396794999536,
            0.0,
            0.6141826860752306,
            1405.1485383676015,
            3.479303337497901,
        ),
        (
            0.021526087727557965,
            0.6613284845208454,
            4.023876918101229,
            0.0,
            0.7062937311590982,
            1034.5021238953157,
            3.6404350579364926,
        ),
        (
            0.01723310275356043,
            0.45955798753899585,
            3.475769543676965,
            1.0,
            0.6523939423950491,
            782.9914508001939,
            3.1670101226665373,
        ),
        (
            0.01942938924877768,
            0.6408730432329341,
            20.050473277001966,
            1.0,
            1.0566515151477698,
            1326.1303272392443,
            6.294360668021564,
        ),
        (
            0.007646280118044819,
            0.5147920989112185,
            12.012747150453238,
            1.0,
            0.839815730517109,
            1459.2818910614887,
            3.375522105139302,
        ),
        (
            0.02264963614899137,
            0.7398130224661512,
            7.420025481333736,
            0.0,
            0.7128964590314053,
            1131.881317449366,
            3.8771398300513216,
        ),
    ] {
        let mut surface = Jump {
            height,
            width,
            strength,
            levels,
            corner,
            noise: 0.0,
        };
        let rate = surface.rate(beta);
        let miss = rate.log_kappa - expected;
        // Eight of the nine bars are at most 2.4e-4 and one is 3.33e-4. Each holds its miss.
        assert!(rate.bar < 4e-4, "{beta}: bar {:e}", rate.bar);
        assert!(
            miss.abs() < rate.bar,
            "{beta}: off by {miss:e}, bar {:e}",
            rate.bar
        );
    }
}

/// The strongest corners. In the first row the forces between the points leave more
/// than the target once the orbit has followed them, and in the second the cosines
/// beyond those of the orbit are few and make the determinant refuse a path that has
/// them. Both rows had no rate.
#[test]
fn a_strong_corner_past_the_turning_point_widens_the_bar() {
    for (height, width, strength, levels, corner, beta, expected) in [
        (
            0.011474795333881866,
            0.4163030246565239,
            15.116092794865656,
            0.0,
            1.0190665921808224,
            1092.9404941473945,
            4.565458543675437,
        ),
        (
            0.024803199901694717,
            0.7310091541157703,
            28.21452066481807,
            1.0,
            0.9039702615484013,
            1181.1700028381435,
            6.516165007786229,
        ),
    ] {
        let mut surface = Jump {
            height,
            width,
            strength,
            levels,
            corner,
            noise: 0.0,
        };
        let rate = surface.rate(beta);
        let miss = rate.log_kappa - expected;
        assert!(rate.at_corner, "{beta}");
        assert!(rate.orbit_bar > 1e-4, "{beta}: {:e}", rate.orbit_bar);
        assert!(rate.bar < 2e-2, "{beta}: bar {:e}", rate.bar);
        assert!(
            miss.abs() < rate.bar,
            "{beta}: off by {miss:e}, bar {:e}",
            rate.bar
        );
    }
}

/// Noise that is smaller than what the corner does shows in the last changes
/// only. It is still in the bar.
#[test]
fn noise_beside_a_corner_is_in_the_bar() {
    for noise in [1e-9, 1e-8, 1e-7] {
        let mut surface = Jump {
            height: 0.011028326529536201,
            width: 0.6,
            strength: 3.0,
            levels: 0.0,
            corner: 0.7,
            noise,
        };
        let rate = surface.rate(1306.5951772878368);
        let miss = rate.log_kappa - 3.0541357911791374;
        assert!(
            miss.abs() < rate.bar,
            "{noise:e}: off by {miss:e}, bar {:e}",
            rate.bar
        );
    }
}

/// `ln κ` comes from the orbit integrated in time from the turning point to the
/// corner and on, with the growth of the vibration across it. Without the forces
/// between the points of the search it was off by 4e-4 with bars of 9e-5.
#[test]
fn an_orbit_beside_a_corner_keeps_its_bar() {
    for (kelvin, ridge, expected) in [
        (
            200.0,
            [
                0.012749904988298377,
                0.34403052428297975,
                -0.16522655663952035,
            ],
            8.90283454858689,
        ),
        (
            130.0,
            [
                0.023188236747160394,
                0.3618931719517632,
                -0.07660007466845187,
            ],
            15.95302819762661,
        ),
    ] {
        for curvature in [ColdCurvature::Surface, ColdCurvature::Interpolated] {
            let [stiffness, corner, bend] = ridge;
            let mut surface = Ridge::new(stiffness, corner, bend);
            let rate = surface.rate(kelvin, curvature);
            let miss = rate.log_kappa - expected;
            assert!(rate.bar < 1.1e-4, "{kelvin}: bar {:e}", rate.bar);
            assert!(miss.abs() < 3e-5, "{kelvin}: off by {miss:e}");
            assert!(surface.calls.contains(&(4 * rate.k_count)));
        }
    }
}

/// The points between those of the search cost nothing where the path has no
/// corner.
#[test]
fn an_orbit_without_a_corner_takes_no_more_points() {
    for curvature in [ColdCurvature::Surface, ColdCurvature::Interpolated] {
        let mut surface = Ridge::new(9.406242811482892e-5, 0.0, 0.0);
        let rate = surface.rate(130.0, curvature);
        assert!((rate.log_kappa - 10.98214908092742).abs() < 5e-6);
        assert!(!surface.calls.contains(&(4 * rate.k_count)));
    }
}

/// The barrier `exp(−u² − |u|³)` with `u = x / WIDTH`. Its curvature has a corner at
/// the top, and its products are differences of four gradients. A vibration across
/// the path stays as it is.
struct Pointed;

impl Pointed {
    const HEIGHT: f64 = 0.011_400_521_626_8;
    const WIDTH: f64 = 0.590_175_794_243_924_6;
    const ACROSS: f64 = 0.05;

    fn height(x: f64) -> f64 {
        let u = (x / Self::WIDTH).abs();
        Self::HEIGHT * (-u * u - u.powi(3)).exp()
    }

    fn slope(x: f64) -> f64 {
        let u = x / Self::WIDTH;
        -(2.0 * u + 3.0 * u * u.abs()) * Self::height(x) / Self::WIDTH
    }

    fn differences(x: f64, step: f64) -> f64 {
        let central = |h: f64| (Self::slope(x + h) - Self::slope(x - h)) / (2.0 * h);
        (4.0 * central(step) - central(2.0 * step)) / 3.0
    }
}

impl Pes for Pointed {
    fn evaluate(&mut self, points: &[f64], count: usize, width: usize, order: u8) -> PesDeriv {
        let (mut energy, mut gradient, mut hessian) = (vec![], vec![], vec![]);
        for x in points.chunks_exact(width).take(count) {
            energy.push(Self::height(x[0]) + 0.5 * Self::ACROSS * x[1] * x[1]);
            gradient.extend([Self::slope(x[0]), Self::ACROSS * x[1]]);
            hessian.extend([Self::differences(x[0], 5e-3), 0.0, 0.0, Self::ACROSS]);
        }
        PesDeriv {
            energy,
            gradient: (order > 0).then_some(gradient),
            hessian: (order > 1).then_some(hessian),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let size = v[0].hypot(v[1]);
        let along = Self::differences(x[0], 5e-3 * v[0].abs() / size);
        let along = if v[0] == 0.0 { 0.0 } else { along * v[0] };
        Ok(vec![along, Self::ACROSS * v[1]])
    }
}

/// `ln κ` is an integral over the barrier, without a determinant.
#[test]
fn a_corner_that_differences_of_forces_smear_out_has_a_rate() {
    let system = ColdSystem {
        masses: &[1.007_825_03 * 1_822.888_486_209; 2],
        x_ts: &[0.0; 2],
        e_ts: Pointed::HEIGHT,
        molecule: false,
        periodic: false,
    };
    let beta = 1.0 / (KB_DEFAULT * 214.2857);
    let rate = cold_ln_kappa_with_options(&mut Pointed, &system, beta, ColdOptions::default())
        .expect("a rate");
    let miss = (rate.log_kappa - 6.202_310_093).abs();
    assert!(
        miss < rate.bar && rate.bar < 1.0e-4,
        "{miss:e} {:e}",
        rate.bar
    );
}

/// Noise pushes the orbit along the vibration that is almost unstable, which the
/// saddle does not have. `ln κ` was off by several times its bar on both barriers.
#[test]
fn noise_along_a_soft_direction_is_in_the_bar_or_refuses_the_rate() {
    for (kelvin, [stiffness, corner, bend], noise, expected, refused) in [
        (
            168.7859427989475,
            [0.021175303539691045, 0.5854037341186243, -0.562828637280775],
            2.7186750972688358e-9,
            10.12611051267309,
            false,
        ),
        (
            228.07275175503614,
            [
                0.02163418902131313,
                0.11289738829813774,
                -0.1392848831291986,
            ],
            3e-8,
            7.4235120352828385,
            true,
        ),
    ] {
        let (mut rates, mut named) = (0, 0);
        for draw in 0..6 {
            let mut surface = Ridge::new(stiffness, corner, bend);
            surface.noise = (noise, draw);
            match surface.try_rate(kelvin, ColdCurvature::Interpolated) {
                Ok(rate) => {
                    let miss = (rate.log_kappa - expected).abs();
                    assert!(
                        miss < rate.bar,
                        "{kelvin}, draw {draw}: off by {miss:e}, bar {:e}",
                        rate.bar
                    );
                    rates += 1;
                }
                Err(SiError::ForceNoise { noise: size, .. }) => {
                    assert!((0.3 * noise..noise).contains(&size), "{size:e}");
                    named += 1;
                }
                // Such noise can also stop the search or refuse the products.
                Err(_) => {}
            }
        }
        if refused {
            assert!(named >= 3, "{kelvin}: {named} refusals name the noise");
        } else {
            // Two draws have no determinant: noise of the products does not explain what its
            // finest levels still change by. One misses that limit by 2 %, so another
            // rounding can move the count. Of 40 draws 32 have a rate.
            assert_eq!(named, 0, "{kelvin}");
            assert!(rates >= 4, "{kelvin}: {rates} rates");
        }
    }
}

/// Where the search has measured the noise on both sides of a soft motion, its error
/// of the orbit missed the softest direction. The rate of the first draw was off
/// by 1.5 times its bar. The push of the last draw is above 1 and is still a bar.
#[test]
fn the_bar_holds_the_push_where_the_search_has_measured_the_noise() -> Result<(), SiError> {
    let expected = 4.052021930627501;
    for draw in [9, 10, 19] {
        let mut surface = Ridge::new(1.7003914515840696e-05, 1.0, 0.0);
        surface.noise = (3.938195573253023e-8, draw);
        let rate = surface.try_rate(205.61746398489757, ColdCurvature::Interpolated)?;
        let miss = (rate.log_kappa - expected).abs();
        assert!(
            miss < rate.bar,
            "draw {draw}: off by {miss:e}, bar {:e}",
            rate.bar
        );
    }
    Ok(())
}
