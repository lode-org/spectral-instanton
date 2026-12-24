//! Paths that leave a symmetry of both surfaces.
//!
//! The reference values are those of a trapezoidal path with the same number of steps in
//! both panels, solved by a separate program and extrapolated from three numbers of steps.

use super::*;

/// Minima at `(-1, 1)` and `(-1, -1)`.
fn two_wells() -> CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv> {
    surface_from(|r| {
        let (x, y) = (r[0] + 1.0, r[1]);
        let away = y * y - 1.0;
        (
            0.5 * x * x + 0.125 * away * away,
            vec![x, 0.5 * y * away],
            vec![1.0, 0.0, 0.0, 1.5 * y * y - 0.5],
        )
    })
}

/// A minimum at `(1, 0)`, as high as the saddle point of [`two_wells`] at `(-1, 0)`.
fn one_well() -> CallbackPes<impl FnMut(&[f64], usize, usize, u8) -> PesDeriv> {
    surface_from(|r| {
        let (x, y) = (r[0] - 1.0, r[1]);
        (
            0.5 * (x * x + y * y) + 0.125,
            vec![x, y],
            vec![1.0, 0.0, 0.0, 1.0],
        )
    })
}

fn mirrored<R: Pes, P: Pes>(reactant: R, product: P, beta: f64) -> DiabaticPair<R, P> {
    DiabaticPair::new(reactant, product, 0.05, 1.0, vec![1.0; 2], beta).unwrap()
}

/// Straight panels on the mirror line `y = 0`.
fn on_the_line(beta: f64) -> LobattoGoldenSeed {
    LobattoGoldenSeed {
        hop: vec![0.0, 0.0],
        tau: 0.45 * beta,
        reactant: vec![-1.0, 1.0],
        reactant_energy_override: None,
        turning_reactant: Some(vec![-0.5, 0.0]),
        turning_product: Some(vec![0.5, 0.0]),
    }
}

/// Straight panels through the hop and the turning points of a path.
fn through(orbit: &LobattoGoldenOrbit, reactant: &[f64]) -> LobattoGoldenSeed {
    LobattoGoldenSeed {
        hop: orbit.hop().to_vec(),
        tau: orbit.tau(),
        reactant: reactant.to_vec(),
        reactant_energy_override: None,
        turning_reactant: Some(orbit.turning_reactant().to_vec()),
        turning_product: Some(orbit.turning_product().to_vec()),
    }
}

/// Rate of `orbit` from the Hessians of the surfaces, checked against two ring polymers
/// with `beads` and twice as many beads on each surface.
fn assert_ring_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    orbit: &LobattoGoldenOrbit,
    reactant: &[f64],
    options: &LobattoGoldenOptions,
    beads: usize,
) {
    let seed = through(orbit, reactant);
    let panels =
        lobatto_golden_rule_prefactor(pair, orbit, &seed, options, Curvature::Surface).unwrap();
    let mut ring = |beads: usize| {
        let ring = rpi_golden_rule_rate(pair, &seed, [beads; 2], options).unwrap();
        [ring.action, ring.log_rate]
    };
    // The ring polymer is second order in the time step.
    let (coarse, fine) = (ring(beads), ring(2 * beads));
    let limit = [0, 1].map(|i| (4.0 * fine[i] - coarse[i]) / 3.0);
    assert_close("action of the ring", limit[0], orbit.action, 1e-4);
    assert_close("ln k", panels.log_rate, limit[1], 1e-4);
}

#[test]
fn a_path_leaves_the_mirror_line_where_it_is_unstable() {
    let beta = 6.0;
    let mut pair = mirrored(
        Counting::new(two_wells(), Answer::Batch, Phase::Saddle),
        Counting::new(one_well(), Answer::Batch, Phase::Saddle),
        beta,
    );
    let seed = on_the_line(beta);
    let options = LobattoSurrogateOptions::default();
    let kept = lobatto_golden_rule_orbit(&mut pair, &seed, &options.base).unwrap();
    // On the line the surfaces are two wells of unit frequency at a distance of two.
    let exact = beta / 8.0 + 2.0 * (beta / 4.0).tanh();
    assert_close("action on the line", kept.action, exact, 1e-10);
    let refused = lobatto_golden_rule_path_rate(
        &mut pair,
        &kept,
        &seed,
        &options.base,
        &PathCurvatureOptions::default(),
        &mut true_hessians,
    );
    assert!(
        matches!(
            refused,
            Err(SiError::Golden(GoldenRefusal::OrbitIndex {
                even: 1,
                odd: 0
            }))
        ),
        "{refused:?}"
    );

    let (order, mut along_the_path) = (8, 0);
    let mut hessians = |pair: &mut DiabaticPair<_, _>, points: &[PathPoint]| {
        along_the_path += points.len();
        true_hessians(pair, points)
    };
    pair.reactant.calls = SurfaceCalls::default();
    pair.product.calls = SurfaceCalls::default();
    let left =
        lobatto_golden_rule_broken_orbit(&mut pair, &kept, &options, order, &mut hessians).unwrap();
    assert_eq!(along_the_path, 2 * (order + 1));
    // The passes ask these surfaces for Hessians too, because they do not learn.
    let mut asked = pair.reactant.calls;
    asked += pair.product.calls;
    assert_eq!(left.calls(), asked);
    assert_close("action", left.action, 2.553345135, 1e-7);
    assert_close("tau", left.tau(), 2.82567451, 1e-6);
    let side = left.hop()[1].signum();
    for (what, got, expected) in [
        ("hop", left.hop(), [0.017489715, 0.216812185]),
        (
            "turning point of the reactant",
            left.turning_reactant(),
            [-0.532300965, 0.366699129],
        ),
        (
            "turning point of the product",
            left.turning_product(),
            [0.614275319, 0.085118509],
        ),
    ] {
        assert_close(what, got[0], expected[0], 1e-6);
        assert_close(what, side * got[1], expected[1], 1e-6);
    }
    assert_ring_rate(&mut pair, &left, &[-1.0, 1.0], &options.base, 32);
}

/// The surfaces learn along the way, and their fit is wrong at the start.
#[test]
fn passes_on_a_fit_leave_the_mirror_line() {
    let beta = 8.0;
    let mut pair = mirrored(
        Learner::new(two_wells(), 0.0),
        Learner::new(one_well(), 0.0),
        beta,
    );
    let options = LobattoSurrogateOptions::default();
    let kept = lobatto_golden_rule_surrogate_orbit(&mut pair, &on_the_line(beta), &options, None);
    let kept = kept.unwrap();
    assert_close("y of the hop", kept.hop()[1], 0.0, 1e-9);
    let before = pair.reactant.true_points + pair.product.true_points;
    let left = lobatto_golden_rule_broken_orbit(&mut pair, &kept, &options, 4, &mut true_hessians)
        .unwrap();
    assert_close("action", left.action, 2.886716099, 1e-6);
    assert_close("tau", left.tau(), 3.2340286, 1e-6);
    assert_close("y of the hop", left.hop()[1].abs(), 0.289046591, 1e-6);
    let asked = pair.reactant.true_points + pair.product.true_points - before;
    assert_eq!(left.calls.gradients + left.calls.hessians, asked);
    assert!(matches!(pair.reactant.phase, Phase::Saddle));
}

#[test]
fn a_stable_path_has_no_other_one_beside_it() {
    let beta = 2.0;
    let mut pair = mirrored(two_wells(), one_well(), beta);
    let options = LobattoSurrogateOptions::default();
    let kept = lobatto_golden_rule_orbit(&mut pair, &on_the_line(beta), &options.base).unwrap();
    let refused =
        lobatto_golden_rule_broken_orbit(&mut pair, &kept, &options, 4, &mut true_hessians);
    assert!(matches!(refused, Err(SiError::Value(_))), "{refused:?}");
}

/// Height of the first atom above the plane of the other three, and its distance to one of
/// them.
fn pyramid_shape(x: &[f64]) -> [f64; 2] {
    let from_first = |atom: usize| [0, 1, 2].map(|a| x[3 * atom + a] - x[a]);
    let [b, c, d] = [1, 2, 3].map(from_first);
    let minus = |p: [f64; 3], q: [f64; 3]| [0, 1, 2].map(|a| p[a] - q[a]);
    let dot = |p: [f64; 3], q: [f64; 3]| -> f64 { p.iter().zip(&q).map(|(a, b)| a * b).sum() };
    let (u, v) = (minus(c, b), minus(d, b));
    let normal = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    [
        (dot(b, normal) / dot(normal, normal).sqrt()).abs(),
        dot(b, b).sqrt(),
    ]
}

/// A pyramidal molecule that becomes flat on the product. The flat path is unstable
/// against the height of the pyramid, and nothing holds the molecule.
#[test]
fn a_free_molecule_leaves_its_plane() {
    let three = 3.0_f64.sqrt();
    let corners = |distance: f64, height: f64| -> Vec<f64> {
        let radius = (distance * distance - height * height).sqrt();
        let (x, y) = (0.5 * radius, 0.5 * three * radius);
        vec![0.0, 0.0, height, radius, 0.0, 0.0, -x, y, 0.0, -x, -y, 0.0]
    };
    let springs = [1.6, 1.6, 1.6, 0.5, 0.5, 0.5];
    let flat = 1.9 * three;
    let masses = [14.0, 2.0, 2.0, 2.0]
        .iter()
        .flat_map(|&mass| [mass; 3])
        .collect();
    let mut pair = DiabaticPair::new(
        molecule(4, [1.6, 1.6, 1.6, 2.3, 2.3, 2.3], springs, 0.0),
        molecule(4, [1.9, 1.9, 1.9, flat, flat, flat], springs, 0.05),
        0.02,
        1.0,
        masses,
        6.0,
    )
    .unwrap();
    // Every spring of the reactant is at rest there.
    let reactant = corners(1.6, (1.6_f64.powi(2) - 2.3_f64.powi(2) / 3.0).sqrt());
    let seed = LobattoGoldenSeed {
        hop: corners(1.67, 0.0),
        tau: 3.5,
        reactant: reactant.clone(),
        reactant_energy_override: None,
        turning_reactant: Some(corners(1.51, 0.0)),
        turning_product: Some(corners(1.8, 0.0)),
    };
    let options = LobattoSurrogateOptions {
        base: LobattoGoldenOptions {
            free_cartesian: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let kept = lobatto_golden_rule_orbit(&mut pair, &seed, &options.base).unwrap();
    assert_close("action of the flat path", kept.action, 1.096834695, 1e-5);
    assert_close("height", pyramid_shape(kept.hop())[0], 0.0, 1e-10);
    let left = lobatto_golden_rule_broken_orbit(&mut pair, &kept, &options, 8, &mut true_hessians)
        .unwrap();
    assert_close("action", left.action, 0.965764309, 1e-5);
    assert_close("tau", left.tau(), 2.34637262, 1e-5);
    for (what, got, expected) in [
        ("hop", left.hop(), [0.618297806, 1.742912797]),
        (
            "turning point of the reactant",
            left.turning_reactant(),
            [0.606752905, 1.621399526],
        ),
        (
            "turning point of the product",
            left.turning_product(),
            [0.628545865, 1.905562859],
        ),
    ] {
        let shape = pyramid_shape(got);
        assert_close(what, shape[0], expected[0], 1e-5);
        assert_close(what, shape[1], expected[1], 1e-5);
    }
    assert_ring_rate(&mut pair, &left, &reactant, &options.base, 16);
}
