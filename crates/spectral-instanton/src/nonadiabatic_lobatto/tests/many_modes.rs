//! Coordinates that are not coupled, all in one matrix and one by one.

use ndarray::Array1;

use super::super::dtn::{sweep_path, SurfacePart};
use super::super::mesh::{total_time_derivatives, LobattoAction, OrbitSamples, TimeCurvature};
use super::super::newton::{find_stationary_path, lowest_fluctuation, NewtonOptions};
use super::super::path_hessian::{all_diagonal, only_diagonal, Entries, SeparateHessian};
use super::super::start::search_split;
use super::starts::{bath, classical_seed};
use super::*;

const LAMBDA: f64 = 27.98;

/// The same action with the second derivatives of each coordinate on their own.
struct OneByOne<'a, R, P>(LobattoAction<'a, R, P>);

fn separated(hessian: PathHessian, d: usize) -> PathHessian {
    let PathHessian::Whole(whole) = hessian else {
        panic!("a small path is solved in one matrix");
    };
    let n = whole.nrows() - 1;
    let mut separate = SeparateHessian::new(d, n);
    for row in 0..n {
        for column in 0..n {
            if row % d == column % d {
                separate.add(row, column, whole[[row, column]]);
            } else {
                assert_eq!(whole[[row, column]], 0.0);
            }
        }
        separate.add_time(row, whole[[row, n]]);
    }
    separate.finish(whole[[n, n]])
}

impl<R: Pes, P: Pes> DiscreteAction for OneByOne<'_, R, P> {
    type Samples = OrbitSamples;

    fn period(&self) -> f64 {
        self.0.period()
    }

    fn hbar(&self) -> f64 {
        self.0.hbar()
    }

    fn sample(&mut self, z: &[f64]) -> Result<OrbitSamples, SiError> {
        self.0.sample(z)
    }

    fn gradient(&self, z: &[f64], samples: &OrbitSamples) -> ActionGradient {
        self.0.gradient(z, samples)
    }

    fn hessian(&mut self, z: &[f64], samples: &OrbitSamples) -> Result<PathHessian, SiError> {
        let d = self.0.mesh.layout.dim;
        Ok(separated(self.0.hessian(z, samples)?, d))
    }

    fn rigid_basis(&self, _: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        Ok(None)
    }
}

/// Path from the split search and the iteration, their steps, the first two derivatives by
/// `tau`, `S''` with the hop held if it is a maximum, and the softest fluctuation.
type Solved = (Vec<f64>, usize, [f64; 2], Option<TimeCurvature>, Vec<f64>);

fn solved<A: DiscreteAction<Samples = OrbitSamples>>(
    action: &mut A,
    mut z: Vec<f64>,
    d: usize,
    whole_steps: bool,
    kick: f64,
) -> Solved {
    let options = NewtonOptions {
        whole_steps,
        ..LobattoGoldenOptions::default().newton()
    };
    let search = search_split(action, &mut z, false, &options).unwrap();
    for value in &mut z[..d] {
        *value += kick;
    }
    let path = find_stationary_path(action, &mut z, None, &options).unwrap();
    assert!(path.converged());
    let state = action.gradient(&z, &path.samples);
    let hessian = action.hessian(&z, &path.samples).unwrap();
    let derivatives = total_time_derivatives(&state.gradient, &hessian, None).unwrap();
    let held = TimeCurvature::with_hop_held(&hessian, d).ok();
    let softest = lowest_fluctuation(action, &z, &path.samples).unwrap();
    let iterations = search.iterations + path.iterations;
    // Its sign is that of the eigensolver.
    let sign = softest.direction[0].signum();
    let mut fluctuation: Vec<f64> = softest.direction.iter().map(|v| sign * v).collect();
    fluctuation.push(softest.curvature);
    (z, iterations, derivatives, held, fluctuation)
}

fn assert_all_close(what: &str, got: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(got.len(), expected.len(), "{what}");
    let away = |a: &Array1<f64>| a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let (got, expected) = (Array1::from(got.to_vec()), Array1::from(expected.to_vec()));
    let error = away(&(&got - &expected)) / away(&expected);
    assert!(error < tolerance, "{what}: {error:e}");
}

#[test]
fn a_path_does_not_depend_on_how_its_modes_are_solved() {
    // The second bath is in the inverted regime.
    for (bias, beta) in [(0.25, 7.194), (1.5, 2.398)] {
        let wells = bath(5, LAMBDA, bias, beta);
        let mesh = LobattoGoldenOptions::default().mesh(5).unwrap();
        let start = mesh
            .seed(&classical_seed(&wells, LAMBDA), beta, 0.0)
            .unwrap();
        // The larger one is far enough for steps at the trust radius.
        for (whole_steps, kick) in [(false, if bias < 1.0 { 9.0 } else { 0.01 }), (true, 0.01)] {
            let mut pairs = [wells.pair(), wells.pair()];
            let [mut whole, separate] = pairs.each_mut().map(|pair| LobattoAction {
                pair,
                mesh: &mesh,
                free_cartesian: false,
                curvature: Curvature::Surface,
                calls: SurfaceCalls::default(),
            });
            let expected = solved(&mut whole, start.clone(), 5, whole_steps, kick);
            let got = solved(&mut OneByOne(separate), start.clone(), 5, whole_steps, kick);
            assert_all_close("path", &got.0, &expected.0, 1e-9);
            assert_eq!(got.1, expected.1, "iterations at bias {bias}");
            assert_close("S''", got.2[1], expected.2[1], 1e-9 * expected.2[1].abs());
            assert!((got.2[0] - expected.2[0]).abs() < 1e-9);
            assert_eq!(got.3.is_some(), bias < 1.0);
            assert_eq!(expected.3.is_some(), bias < 1.0);
            if let (Some(own), Some(exact)) = (got.3, expected.3) {
                let [coupling, exact_coupling] =
                    [&own, &exact].map(|time| time.hop_coupling.as_deref().unwrap());
                assert_all_close("S'' of a held hop", &[own.value], &[exact.value], 1e-9);
                assert_all_close("its coupling", coupling, exact_coupling, 1e-9);
            }
            assert_close(
                "curvature",
                got.4[got.4.len() - 1],
                expected.4[got.4.len() - 1],
                1e-9,
            );
            assert_all_close("fluctuation", &got.4, &expected.4, 1e-6);
        }
    }
}

/// The determinant for the diagonal Hessians `omega^2 (1 + c t)` at a time `t` from 0 to 1 in each
/// of three elements, with the coordinates together and one by one.
fn both_determinants(omega: &[f64], durations: [f64; 2], growth: f64) -> [DtnTwoPanelResult; 2] {
    let d = omega.len();
    let masses: Vec<f64> = (0..d).map(|a| 1.0 + a as f64).collect();
    let curvature = |alpha: usize, (element, xi): (usize, f64), a: usize| {
        let time = (element as f64 + 0.5 * (xi + 1.0)) / 3.0;
        masses[a] * omega[a].powi(2) * (1.0 + growth * (1 + alpha) as f64 * time)
    };
    let whole = |alpha: usize, node: (usize, f64)| {
        let mut hessian = vec![0.0; d * d];
        for a in 0..d {
            hessian[a * (d + 1)] = curvature(alpha, node, a);
        }
        hessian
    };
    let nodes: Vec<_> = (0..3)
        .flat_map(|e| [-0.9, 0.0, 0.9].map(|xi| (e, xi)))
        .collect();
    let along = [0, 1].map(|alpha| nodes.iter().map(|&node| whole(alpha, node)).collect());
    let options = LobattoGoldenOptions::default();
    let together = SweepMesh::new(
        &equal_shares([3, 3]),
        durations,
        &masses,
        &along,
        8,
        &options,
    )
    .unwrap();
    assert!(together.by_coordinate.is_none());
    let mut separate = together.clone();
    separate.separate(durations, &masses, &along, &options);
    let elements = |parts: &[usize]| parts.iter().sum::<usize>();
    let own = separate.by_coordinate.as_ref().unwrap();
    assert!(elements(&own[0][0]) < elements(&together.parts[0]));
    [together, separate].map(|mesh| {
        let expected = if mesh.by_coordinate.is_some() {
            SurfacePart::Diagonal
        } else {
            SurfacePart::Whole
        };
        sweep_path(
            &mesh,
            &vec![0.0; d],
            durations,
            &masses,
            false,
            &(-1.0).into(),
            &mut |alpha, nodes, part| {
                assert_eq!(part, expected);
                let each = nodes.iter().map(|&node| match part {
                    SurfacePart::Whole => whole(alpha, node),
                    SurfacePart::Diagonal => (0..d).map(|a| curvature(alpha, node, a)).collect(),
                });
                Ok(each.collect())
            },
        )
        .unwrap()
    })
}

#[test]
fn a_determinant_does_not_depend_on_how_its_modes_are_swept() {
    for (durations, growth) in [([2.3, 1.1], 0.3), ([3.0, -0.4], 0.0)] {
        let omega = [0.3, 14.0, 2.0, 0.31];
        let [together, separate] = both_determinants(&omega, durations, growth);
        let error = (together.log_prefactor_ratio - separate.log_prefactor_ratio).abs();
        // The elements differ too, and with them the error of each determinant.
        assert!(error < 1e-7, "{durations:?}: {error:e}");
        assert_eq!(together.elements, separate.elements);
    }
}

#[test]
fn a_surface_that_couples_its_coordinates_is_not_taken_apart() {
    let wells = Wells {
        angle: 0.3,
        ..bath(4, LAMBDA, 0.25, 2.398)
    };
    let mut pair = wells.pair();
    let (_, _, hessians) = surface_hessians(
        surface(&mut pair, 0),
        &[0.1; 4],
        4,
        &mut SurfaceCalls::default(),
    )
    .unwrap();
    assert!(!all_diagonal(&[hessians.clone(), Vec::new()], 4));
    assert!(only_diagonal(&hessians[0], 4).is_err());
    assert_eq!(only_diagonal(&[2.0, 0.0, 0.0, 3.0], 2).unwrap(), [2.0, 3.0]);
}
