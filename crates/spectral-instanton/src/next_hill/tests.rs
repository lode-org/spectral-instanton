use super::*;
use crate::cold::cold_ln_kappa_with_orbit;
use crate::{PesDeriv, KB_DEFAULT};

pub(crate) const MASSES: [f64; 2] = [1.008 * 1822.888_486; 2];
const HEIGHT: f64 = 0.011_028_326_529_536_2;
const WIDTH: f64 = 0.6;
const STIFFNESS: f64 = 0.05;

/// A Gaussian barrier along `x` with a second hill behind its top, and a harmonic mode
/// along `y` whose rest place moves by `bend` along the path.
#[derive(Clone, Copy)]
pub(crate) struct TwoHills {
    pub second: Second,
    pub bend: f64,
}

/// The second hill, with lengths in widths of the first.
#[derive(Clone, Copy)]
pub(crate) enum Second {
    /// The barrier stops to fall at this distance and rises to 1.33 of its height.
    From(f64),
    /// A Gaussian of 1.2 of the height and 0.7 of the width at this distance.
    At(f64),
}

impl TwoHills {
    pub(crate) fn straight(second: Second) -> Self {
        Self { second, bend: 0.0 }
    }

    /// Value and two derivatives by `s = x / WIDTH` of the potential along the path.
    fn along(&self, s: f64) -> [f64; 3] {
        let gauss = |height: f64, centre: f64, width: f64| {
            let z = (s - centre) / width;
            let value = height * (-z * z).exp();
            [
                value,
                -2.0 * z * value / width,
                (4.0 * z * z - 2.0) * value / (width * width),
            ]
        };
        match self.second {
            Second::At(centre) => {
                let (one, two) = (gauss(HEIGHT, 0.0, 1.0), gauss(1.2 * HEIGHT, centre, 0.7));
                std::array::from_fn(|i| one[i] + two[i])
            }
            Second::From(start) => {
                let p = s - start;
                let rise = if p > 0.0 {
                    let (value, slope) = ((-0.25 / p).exp(), 0.25 / (p * p));
                    [
                        value,
                        value * slope,
                        value * (slope * slope - 0.5 / p.powi(3)),
                    ]
                } else {
                    [0.0; 3]
                };
                let value = HEIGHT * (rise[0] - s * s).exp();
                let slope = rise[1] - 2.0 * s;
                [
                    value,
                    slope * value,
                    (slope * slope + rise[2] - 2.0) * value,
                ]
            }
        }
    }

    fn at(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 3]) {
        let s = x / WIDTH;
        let v = self.along(s);
        let place = [
            self.bend * s.tanh(),
            self.bend * s.cosh().powi(-2),
            -2.0 * self.bend * s.tanh() * s.cosh().powi(-2),
        ];
        let off = y - place[0];
        (
            v[0] + 0.5 * STIFFNESS * off * off,
            [(v[1] - STIFFNESS * off * place[1]) / WIDTH, STIFFNESS * off],
            [
                (v[2] + STIFFNESS * (place[1] * place[1] - off * place[2])) / (WIDTH * WIDTH),
                -STIFFNESS * place[1] / WIDTH,
                STIFFNESS,
            ],
        )
    }

    pub(crate) fn saddle(&self) -> [f64; 2] {
        let mut s = 0.0;
        for _ in 0..50 {
            let v = self.along(s);
            s -= v[1] / v[2];
        }
        [s * WIDTH, self.bend * s.tanh()]
    }

    pub(crate) fn energy(&self, [x, y]: [f64; 2]) -> f64 {
        self.at(x, y).0
    }

    fn behind(&mut self, kelvin: f64) -> Option<Behind> {
        let (x_ts, beta) = (self.saddle(), 1.0 / (KB_DEFAULT * kelvin));
        let system = system(&x_ts, self.energy(x_ts));
        let mut orbit = None;
        let small = cold_ln_kappa_with_orbit(
            self,
            &system,
            beta,
            ColdOptions::default(),
            |coeff, k_count, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )
        .expect("the orbit from the saddle");
        let orbit = orbit.expect("orbit");
        let below = below_from(&orbit, &MASSES, beta, small.action).expect("an energy");
        let on_the_surface = system.e_ts - self.energy([orbit.at_mapped(0.0)[0], 0.0]);
        if self.bend == 0.0 {
            assert!((below - on_the_surface).abs() < 1.0e-6 * HEIGHT);
        }
        let ends = ends_in_a_dip(&orbit, &MASSES, beta, |_| Ok(below));
        let ends = ends.expect("an end")?;
        Some(look(self, &system, &ends).expect("a path"))
    }
}

fn system(x_ts: &[f64], e_ts: f64) -> ColdSystem<'_> {
    ColdSystem {
        masses: &MASSES,
        x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    }
}

impl Pes for TwoHills {
    fn evaluate(&mut self, points: &[f64], _: usize, _: usize, order: u8) -> PesDeriv {
        let all: Vec<_> = points.chunks(2).map(|q| self.at(q[0], q[1])).collect();
        PesDeriv {
            energy: all.iter().map(|one| one.0).collect(),
            gradient: (order >= 1).then(|| all.iter().flat_map(|one| one.1).collect()),
            hessian: (order >= 2).then(|| {
                all.iter()
                    .flat_map(|one| [one.2[0], one.2[1], one.2[1], one.2[2]])
                    .collect()
            }),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let h = self.at(x[0], x[1]).2;
        Ok(vec![h[0] * v[0] + h[1] * v[1], h[1] * v[0] + h[2] * v[1]])
    }
}

/// `ln κ` of the wave at 96.7353 K, and that of the one-dimensional orbit through both
/// hills, for the barrier that rises again from a tenth of its width on.
const EXACT: f64 = 16.827;
const BOTH_HILLS: f64 = 16.526;

#[test]
fn a_dip_too_shallow_for_a_level_gives_the_orbit_through_both_hills() {
    let mut pes = TwoHills::straight(Second::From(0.1));
    let Some(Behind::Hills(hills)) = pes.behind(96.7353) else {
        panic!("no second hill")
    };
    assert!((hills.next_hill / HEIGHT - 0.334).abs() < 0.002);
    assert!((hills.dip_depth / HEIGHT - 0.0175).abs() < 0.0005);
    assert!(hills.level > 0.0);
    let x_ts = pes.saddle();
    let system = system(&x_ts, HEIGHT);
    let beta = 1.0 / (KB_DEFAULT * 96.7353);
    let over = (hills.rate(
        &mut pes,
        &system,
        beta,
        ColdOptions::default(),
        |_, _, _| Ok(()),
    ))
    .expect("the orbit through both hills");
    let ln_kappa = over.rate.log_kappa;
    assert!((ln_kappa - BOTH_HILLS).abs() < 2.0e-3, "{ln_kappa}");
    let bar = LEAST_BAR + over.wave.abs() + over.rate.bar;
    assert!((EXACT - ln_kappa).abs() < bar && bar < MOST_BAR, "{bar}");
}

#[test]
fn the_path_over_the_next_hill_follows_a_bend() {
    let straight = TwoHills::straight(Second::From(0.1)).behind(116.0823);
    let Some(Behind::Hills(straight)) = straight else {
        panic!("no second hill")
    };
    for bend in [0.2, -0.2] {
        let mut pes = TwoHills {
            second: Second::From(0.1),
            bend,
        };
        let Some(Behind::Hills(hills)) = pes.behind(116.0823) else {
            panic!("no second hill")
        };
        let change = (hills.next_hill - straight.next_hill) / HEIGHT;
        assert!(change.abs() < 0.01, "{change}");
        let ends = hills.course.ends(0.2 * HEIGHT).expect("two ends");
        for end in ends {
            let at = hills.course.point(end);
            let energy = pes.energy([at[0], at[1]]);
            assert!((energy / HEIGHT - 0.2).abs() < 0.02, "{energy}");
        }
    }
}

#[test]
fn a_dip_with_a_level_is_a_well_and_one_between_is_neither() {
    let mut well = TwoHills::straight(Second::At(3.0));
    assert!(well.behind(116.0823).is_none());
    let x_ts = well.saddle();
    let ends = Ends {
        tip: vec![1.5 * WIDTH, 0.0],
    };
    let energy = well.energy(x_ts);
    let behind = look(&mut well, &system(&x_ts, energy), &ends).expect("a look");
    assert!(matches!(behind, Behind::Well));

    let mut between = TwoHills::straight(Second::At(1.8));
    let x_ts = between.saddle();
    let energy = between.energy(x_ts);
    let behind = look(
        &mut between,
        &system(&x_ts, energy),
        &Ends {
            tip: vec![0.9 * WIDTH, 0.0],
        },
    )
    .expect("a look");
    let Behind::Resonance { depth, level } = behind else {
        panic!("{behind:?}")
    };
    assert!((depth / energy - 0.327).abs() < 0.002);
    assert!(level.abs() < 0.5 * depth);
}

#[test]
fn an_orbit_that_cannot_be_drawn_is_an_error() {
    let mut pes = TwoHills::straight(Second::From(0.1));
    let Some(Behind::Hills(hills)) = pes.behind(96.7353) else {
        panic!("no second hill")
    };
    let above_both = 2.0 * HEIGHT;
    assert!(hills.course.cosines(above_both, 3000.0, 64).is_err());
}

/// An Eckart barrier `V sech²(s / a)` has this transmission.
fn eckart(energy: f64, height: f64, a: f64) -> f64 {
    let k = (2.0 * energy).sqrt();
    let d = 0.5 * PI * (8.0 * height * a * a - 1.0).sqrt();
    let s = (PI * k * a).sinh().powi(2);
    s / (s + d.cosh().powi(2))
}

#[test]
fn the_wave_has_the_transmission_of_an_eckart_barrier() {
    let (height, a) = (0.01, 30.0);
    let step = 20.0 * a / (POINTS - 1) as f64;
    let grid = (0..POINTS)
        .map(|i| height * ((i as f64 * step / a - 10.0).cosh()).powi(-2))
        .collect();
    let course = Course {
        s: vec![0.0, 20.0 * a],
        nodes: vec![[vec![0.0], vec![1.0]], [vec![20.0 * a], vec![1.0]]],
        grid,
        step,
        dip: POINTS / 2,
    };
    for part in [0.1, 0.5, 0.9, 1.1] {
        let (found, exact) = (
            course.transmission(part * height),
            eckart(part * height, height, a),
        );
        assert!(
            (found / exact - 1.0).abs() < 2.0e-3,
            "{part}: {found:e} {exact:e}"
        );
    }
}
