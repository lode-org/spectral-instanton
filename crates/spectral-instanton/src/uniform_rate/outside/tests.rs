use super::{free_waves, Mesh, Outside};
use crate::outer_path::{End, Side, Station};
use crate::spectral::PI;
use crate::KB_DEFAULT;

const CM: f64 = 1.0 / 219_474.631_363_2;
const HEIGHT: f64 = 0.0239;

fn width() -> f64 {
    (2.0 * HEIGHT).sqrt() / (2.0 * PI * KB_DEFAULT * 340.71)
}

/// `V`, `V'` and `V''` of `height · sech²((x - centre)/width)`.
fn bump(x: f64, height: f64, centre: f64, width: f64) -> [f64; 3] {
    let y = (x - centre) / width;
    let (tanh, square) = (y.tanh(), y.cosh().powi(-2));
    [
        height * square,
        -2.0 * height * square * tanh / width,
        height * square * (6.0 * tanh * tanh - 2.0) / (width * width),
    ]
}

/// One side of a barrier with a crossover at 340.71 K and a well beside it.
/// `drop` is the fall to the other side, `radius` the distance of the two
/// species at the saddle.
fn side(depth: f64, drop: f64, radius: f64, outwards: f64, length: f64) -> Side {
    let a = width();
    let stations = (0..=(length / 0.12) as usize).map(|i| {
        let s = 0.12 * a * i as f64;
        let x = outwards * s;
        let well = bump(x, -depth * CM, 3.2 * a, 1.1 * a);
        let (tanh, square) = ((x / a).tanh(), (x / a).cosh().powi(-2));
        let fall = [
            -0.5 * drop * CM * (1.0 - tanh),
            0.5 * drop * CM * square / a,
            -drop * CM * square * tanh / (a * a),
        ];
        let barrier = bump(x, HEIGHT, 0.0, a);
        let [energy, slope, curvature] = std::array::from_fn(|k| barrier[k] + well[k] + fall[k]);
        Station {
            s,
            energy,
            slope: outwards * slope,
            curvature,
            zero_point: 0.0,
            doubt: 0.0,
            held: 0.0,
            dips: 0.0,
            rotation: if radius > 0.0 {
                0.5 / (radius + x).powi(2)
            } else {
                0.0
            },
        }
    });
    Side {
        stations: stations.collect(),
        end: if outwards < 0.0 && drop > 0.0 {
            End::Deep
        } else {
            End::Flat(0.0)
        },
    }
}

/// `ln` of the factor of one side, against Numerov integration of the wave.
#[test]
fn a_well_beside_the_barrier_changes_the_flux_of_its_side() {
    for (depth, expected) in [
        (0.0, [-0.1003, 0.0344, 0.0555]),
        (70.0, [0.7784, 0.2515, 0.0116]),
        (200.0, [-0.7038, -0.2273, 0.0069]),
    ] {
        let mesh = Mesh::new(
            &side(depth, 0.0, 0.0, 1.0, 12.0),
            0.0,
            [0.0; 2],
            [0.0, 1.0],
            0.0,
        );
        for (energy, expected) in [10.0, 40.0, 200.0].into_iter().zip(expected) {
            let (flux, _) = mesh.flux(energy * CM, 0);
            let found = flux + 2.0 * mesh.inside(energy * CM, 0.0);
            assert!(
                (found - expected).abs() < 2.0e-3,
                "{depth} {energy} {found}"
            );
        }
    }
}

/// Two species 8 bohr apart at the saddle, with all their partial waves,
/// against the exact sum over the angular momenta. The semiclassical sum has the
/// actions of negative energies, as the rate of an orbit that turns.
#[test]
#[allow(clippy::approx_constant)]
fn the_partial_waves_share_one_energy() {
    let quantum = (2.0 * PI * KB_DEFAULT * 340.71).powi(2) / (4.0 * HEIGHT);
    let radius = 8.0 * (0.95 * 1_822.888_486_209_f64).sqrt();
    for (depth, expected) in [
        (0.0, [-1.326, -0.301, 0.125]),
        (70.0, [0.329, 0.451, 0.348]),
        (200.0, [-2.816, -1.273, -0.32]),
    ] {
        let sides = [
            side(depth, 2000.0, radius, 1.0, 40.0),
            side(depth, 2000.0, radius, -1.0, 4.0),
        ];
        let outside = Outside::new([&sides[0], &sides[1]], 0.0, quantum).expect("outside");
        for (energy, expected) in [5.0, 20.0, 60.0].into_iter().zip(expected) {
            let found = outside.mean(0.99 * energy * CM, 1.01 * energy * CM)[0].ln();
            assert!((found - expected).abs() < 0.03, "{depth} {energy} {found}");
        }
    }
}

/// The sum over the partial waves of species of a million amu took many minutes
/// before it was refused.
#[test]
fn a_sum_over_partial_waves_that_cannot_end_is_not_begun() {
    let quantum = (2.0 * PI * KB_DEFAULT * 340.71).powi(2) / (4.0 * HEIGHT);
    let of = |radius: f64| {
        let sides = [
            side(70.0, 2000.0, radius, 1.0, 12.0),
            side(70.0, 2000.0, radius, -1.0, 4.0),
        ];
        Outside::new([&sides[0], &sides[1]], 0.0, quantum)
    };
    let started = std::time::Instant::now();
    let error = of(3.0e5).err().expect("a refusal").to_string();
    assert!(error.contains("do not end"), "{error}");
    assert!(started.elapsed().as_secs() < 20);

    let light = of(3.0e2).expect("outside");
    for (energy, expected) in [(5.0, 0.3931), (20.0, 0.4732), (60.0, 0.3575)] {
        let found = light.mean(0.99 * energy * CM, 1.01 * energy * CM)[0].ln();
        assert!((found - expected).abs() < 1.0e-3, "{energy} {found}");
    }
}

#[test]
fn what_the_stations_are_known_to_makes_further_factors() {
    let quantum = (2.0 * PI * KB_DEFAULT * 340.71).powi(2) / (4.0 * HEIGHT);
    let at = |doubt: f64, held: f64, dips: f64| {
        let mut one = side(70.0, 0.0, 0.0, 1.0, 12.0);
        for station in &mut one.stations[20..40] {
            station.doubt = doubt * CM;
            station.zero_point = -(held + dips) * CM;
            station.held = held * CM;
            station.dips = dips * CM;
        }
        let outside = Outside::new([&one, &one], 0.0, quantum).expect("outside");
        outside.mean(0.0, 20.0 * CM)
    };
    let plain = at(0.0, 0.0, 0.0);
    assert!(plain[1..].iter().all(|other| *other == plain[0]));
    let open = at(10.0, 0.0, 0.0);
    assert!((open[0] - plain[0]).abs() < 1.0e-12 * plain[0]);
    assert!(open[1] < open[0] && open[0] != open[2], "{open:?}");
    // A well of zero-point energy is not in the best value.
    let soft = at(0.0, 30.0, 0.0);
    assert!(
        (soft[0] / plain[0] - 1.0).abs() < 1.0e-9,
        "{soft:?} {plain:?}"
    );
    assert!((soft[2] / plain[0] - 1.0).abs() > 0.05, "{soft:?}");
    // The dip of a mode that stays stiff is, and the bar has the rate without it.
    let stiff = at(0.0, 0.0, 30.0);
    assert!((stiff[0] / soft[2] - 1.0).abs() < 1.0e-9, "{stiff:?}");
    assert!((stiff[1] / plain[0] - 1.0).abs() < 1.0e-9, "{stiff:?}");
}

#[test]
fn a_path_that_ends_elsewhere_is_no_path_to_the_reactants() {
    let one = side(0.0, 0.0, 0.0, 1.0, 12.0);
    let found = Outside::new([&one, &one], 100.0 * CM, 1.0 * CM);
    assert!(found.is_err());
}

#[test]
fn free_waves_solve_the_radial_equation() {
    for x in [0.3_f64, 4.0, 30.0] {
        let (sine, cosine) = x.sin_cos();
        let [[first, _], [second, _]] = free_waves(1, x);
        assert!((first - (sine / x - cosine)).abs() < 1.0e-12);
        assert!((second - (cosine / x + sine)).abs() < 1.0e-12 * second.abs());
        for l in [0, 2, 9, 25] {
            let [[f, df], [g, dg]] = free_waves(l, x);
            assert!((f * dg - df * g + 1.0).abs() < 1.0e-9, "{l} {x}");
            let step = 1.0e-4;
            let near = [x - step, x + step].map(|x| free_waves(l, x)[0][0]);
            let slope = (near[1] - near[0]) / (2.0 * step);
            assert!(
                (slope - df).abs()
                    < 1.0e-6 * df.abs().max(1.0e-30) + 1.0e-7 * f.abs() * (l * l) as f64 / (x * x),
                "{l} {x}"
            );
        }
    }
}
