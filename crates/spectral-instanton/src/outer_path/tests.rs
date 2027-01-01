use super::{hindered, hold, icosahedral, walk, End, Scale, Station};
use crate::spectral::{ExternalMotion, PI};
use crate::{ColdSystem, Pes, PesDeriv, SiError, KB_DEFAULT};

const CM: f64 = 1.0 / 219_474.631_363_2;
const HEIGHT: f64 = 0.0239;

/// A barrier with a well of 70 cm^-1 on each side, and a mode across the path
/// that falls from 500 to 200 cm^-1.
struct Wells {
    width: f64,
}

impl Wells {
    fn new() -> Self {
        Self {
            width: (2.0 * HEIGHT).sqrt() / (2.0 * PI * KB_DEFAULT * 340.71),
        }
    }

    fn at(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 3]) {
        let mut along = [0.0; 3];
        for (height, centre, width) in [
            (HEIGHT, 0.0, 1.0),
            (-70.0 * CM, 3.2, 1.1),
            (-70.0 * CM, -3.2, 1.1),
        ] {
            let width = width * self.width;
            let z = (x - centre * self.width) / width;
            let (tanh, square) = (z.tanh(), z.cosh().powi(-2));
            along[0] += height * square;
            along[1] -= 2.0 * height * square * tanh / width;
            along[2] += height * square * (6.0 * tanh * tanh - 2.0) / (width * width);
        }
        let z = x / self.width;
        let (tanh, square) = (z.tanh(), z.cosh().powi(-2));
        let change = (500.0 * CM).powi(2) - (200.0 * CM).powi(2);
        let stiff = [
            (200.0 * CM).powi(2) + change * square,
            -2.0 * change * square * tanh / self.width,
            change * square * (6.0 * tanh * tanh - 2.0) / (self.width * self.width),
        ];
        (
            along[0] + 0.5 * stiff[0] * y * y,
            [along[1] + 0.5 * stiff[1] * y * y, stiff[0] * y],
            [along[2] + 0.5 * stiff[2] * y * y, stiff[1] * y, stiff[0]],
        )
    }
}

impl Pes for Wells {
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

#[test]
fn the_path_goes_through_the_well_to_where_the_potential_is_flat() {
    let mut pes = Wells::new();
    let width = pes.width;
    let system = ColdSystem {
        masses: &[1.0, 1.0],
        x_ts: &[0.0, 0.0],
        e_ts: pes.at(0.0, 0.0).0,
        molecule: false,
        periodic: false,
    };
    let scale = Scale {
        level: 100.0 * CM,
        quantum: (2.0 * PI * KB_DEFAULT * 340.71).powi(2) / (4.0 * HEIGHT),
        width,
    };
    for sign in [1.0, -1.0] {
        let side =
            walk(&mut pes, &system, ExternalMotion::None, &[sign, 0.0], scale).expect("path");
        assert!((10..40).contains(&side.stations.len()));
        let End::Flat(end) = side.end else {
            panic!("the path has no end")
        };
        assert!(
            (end - 100.0 * CM).abs() < 0.02 * scale.quantum,
            "{}",
            end / CM
        );
        for station in &side.stations {
            let (energy, slope, curvature) = pes.at(sign * station.s, 0.0);
            assert!((station.energy - energy).abs() < 1.0e-9);
            assert!((station.slope - sign * slope[0]).abs() < 1.0e-9);
            assert!((station.curvature - curvature[0]).abs() < 1.0e-9);
            assert!((station.zero_point - 0.5 * curvature[2].sqrt()).abs() < 1.0e-9);
            assert_eq!((station.doubt, station.held, station.dips), (0.0, 0.0, 0.0));
        }
        let lowest = (side.stations.iter()).fold(0.0_f64, |low, one| low.min(one.energy));
        assert!(lowest < -40.0 * CM, "{}", lowest / CM);
    }
}

#[test]
fn only_a_mode_that_goes_soft_is_held() {
    let station = Station {
        s: 0.0,
        energy: 0.0,
        slope: 0.0,
        curvature: 0.0,
        zero_point: 0.0,
        doubt: 0.0,
        held: 0.0,
        dips: 0.0,
        rotation: 0.0,
    };
    let mut stations = vec![station; 3];
    // The second falls to half of its last frequency, the first only to 0.9.
    let frequencies = [vec![5.0, 4.0], vec![2.7, 1.0], vec![3.0, 2.0]];
    hold(&mut stations, &frequencies);
    let held: Vec<f64> = stations.iter().map(|one| one.held).collect();
    assert_eq!(held, [0.0, 0.5, 0.0]);
    let dips: Vec<f64> = stations.iter().map(|one| one.dips).collect();
    assert!((dips[1] - 0.15).abs() < 1.0e-12 && dips[0] == 0.0 && dips[2] == 0.0);
    hold(&mut [], &[]);
}

/// The bond that the products make has a frequency there that nothing at the saddle has.
#[test]
fn a_bond_of_the_products_does_not_raise_the_saddle() {
    let station = Station {
        s: 0.0,
        energy: 0.0,
        slope: 0.0,
        curvature: 0.0,
        zero_point: 0.0,
        doubt: 0.0,
        held: 0.0,
        dips: 0.0,
        rotation: 0.0,
    };
    let mut stations = vec![station; 3];
    hold(
        &mut stations,
        &[vec![3.0, 2.0], vec![3.2, 1.0], vec![4.4, 3.0]],
    );
    let held: Vec<f64> = stations.iter().map(|one| one.held).collect();
    assert_eq!(held, [0.0, 0.5, 0.0]);
    assert!(stations.iter().all(|one| one.dips == 0.0));
}

/// A barrier along a curve that bends next to the saddle, with a stiff mode across it:
/// `V = f(x) + w² (y - g(x))²/2` with `g = bend·width²·tanh²(x/width)`.
struct Curve {
    height: f64,
    width: f64,
    stiff: f64,
    bend: f64,
}

impl Curve {
    fn at(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 3]) {
        let z = x / self.width;
        let (tanh, square) = (z.tanh(), z.cosh().powi(-2));
        let (scale, k) = (self.bend * self.width, self.stiff * self.stiff);
        let off = y - scale * self.width * tanh * tanh;
        let turn = 2.0 * scale * tanh * square;
        let more = 2.0 * self.bend * square * (square - 2.0 * tanh * tanh);
        (
            self.height * square + 0.5 * k * off * off,
            [
                -2.0 * self.height * square * tanh / self.width - k * off * turn,
                k * off,
            ],
            [
                self.height * square * (6.0 * tanh * tanh - 2.0) / (self.width * self.width)
                    + k * (turn * turn - off * more),
                -k * turn,
                k,
            ],
        )
    }
}

impl Pes for Curve {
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

/// Across the curve the frequency is `w √(1 + g'²)`. A direction beside the curve mixes it
/// with the motion along the path.
#[test]
fn the_first_steps_follow_a_path_that_bends() {
    let mut pes = Curve {
        height: 0.018,
        width: 30.0,
        stiff: 0.0154,
        bend: 0.015,
    };
    let system = ColdSystem {
        masses: &[1.0, 1.0],
        x_ts: &[0.0, 0.0],
        e_ts: 0.018,
        molecule: false,
        periodic: false,
    };
    let scale = Scale {
        level: 0.5 * 0.0154,
        quantum: 5.0e-4,
        width: 30.0,
    };
    for sign in [1.0, -1.0] {
        let side =
            walk(&mut pes, &system, ExternalMotion::None, &[sign, 0.0], scale).expect("path");
        for station in &side.stations {
            // The energy along the valley tells where on the curve the station is.
            let z = (pes.height / station.energy).sqrt().max(1.0).acosh();
            let turn = 2.0 * pes.bend * pes.width * z.tanh() * z.cosh().powi(-2);
            let across = pes.stiff * (1.0 + turn * turn).sqrt();
            let miss = station.zero_point / (0.5 * across) - 1.0;
            assert!(miss.abs() < 0.01, "{sign} {} {miss}", station.s);
        }
    }
}

/// Rotations that average every polynomial of the fifth degree over the sphere.
#[test]
fn the_rotations_of_the_icosahedron_average_over_all_orientations() {
    let turns = icosahedral();
    assert_eq!(turns.len(), 60);
    let start = [0.36, 0.48, 0.8];
    let mean = |power: i32| {
        turns
            .iter()
            .map(|turn| (0..3).map(|j| turn[2][j] * start[j]).sum::<f64>())
            .map(|z| z.powi(power))
            .sum::<f64>()
            / 60.0
    };
    for (power, expected) in [(1, 0.0), (2, 1.0 / 3.0), (3, 0.0), (4, 0.2), (5, 0.0)] {
        assert!((mean(power) - expected).abs() < 1.0e-12, "{power}");
    }
}

/// Lowest level of `B L² + k (1 - cos θ)`, from its matrix in Legendre functions.
#[test]
fn a_hindered_turn_goes_from_a_bend_to_a_free_rotation() {
    let constant = 5.0;
    let level = |k: f64| {
        const N: usize = 40;
        let mut matrix = vec![0.0; N * N];
        for l in 0..N {
            matrix[l * N + l] = constant * (l * (l + 1)) as f64 + k;
            if l + 1 < N {
                let m = (l + 1) as f64;
                let next = -k * m / (4.0 * m * m - 1.0).sqrt();
                matrix[l * N + l + 1] = next;
                matrix[(l + 1) * N + l] = next;
            }
        }
        let values = crate::linalg::eigh(&matrix, N).expect("levels").0;
        values.into_iter().fold(f64::INFINITY, f64::min)
    };
    for k in [0.1, 1.0, 5.0, 30.0, 200.0, 2000.0] {
        // Two bends of frequency √(2 B k), and a potential of mean k.
        let (found, open) = hindered((2.0 * constant * k).sqrt(), k, k / 3.0_f64.sqrt(), constant);
        let exact = level(k);
        assert!((found / exact - 1.0).abs() < 0.05, "{k}: {found} {exact}");
        assert!(open >= 0.0 && open < 0.5 * found, "{k}: {open}");
    }
    assert_eq!(hindered(3.0, f64::NAN, 1.0, constant), (3.0, 0.0));
}
