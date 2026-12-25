//! Action of the ring, its stationary paths and the expansion around them.

use std::cell::Cell;

use super::super::branch::{Bounds, Branch, Flux, Symmetry};
use super::super::half_ring::{HalfRing, HalfRingSpec, Mesh, PanelTime};
use super::super::model::Reduced;
use super::super::nested::Rules;
use super::super::reference_element::Element;
use super::super::stationary::{Problem, Stationary};
use super::super::{golden_rule_analytic_rate_zr, Refusal, ZarotiadisDoubleHarmonic, PI};
use super::{assert_all_close, assert_close, derivative, BiasedHarmonic};
use crate::linalg;

const N0: Flux = Flux::Nuclear(0);
const N1: Flux = Flux::Nuclear(1);
const E: Flux = Flux::Electronic;

/// One of every set of flux operators that are equal by symmetry.
const PAIRS: [[Flux; 2]; 4] = [[N0, N0], [N0, N1], [N0, E], [E, E]];

fn problem(
    model: &ZarotiadisDoubleHarmonic,
    delta: f64,
    (elements, degree): (usize, usize),
) -> Problem<'_> {
    Problem {
        system: Reduced::new(model, model.beta, delta).unwrap(),
        mesh: Mesh::new(elements, Element::new(degree).unwrap()),
        max_newton_iters: 50,
        tolerance: 1e-10,
        ring_evaluations: Cell::new(0),
        coarse: Cell::new(false),
    }
}

fn point(x: f64) -> Bounds {
    Bounds { low: x, high: x }
}

fn summit(problem: &Problem, flux: [Flux; 2], x_alpha: f64) -> Option<Stationary> {
    let branch = Branch::of_wells(flux);
    let bounds = branch.bounds(x_alpha);
    let seed = problem.seed(&branch, &bounds);
    problem.summit(&branch, &bounds, &seed).unwrap()
}

#[test]
fn half_ring_derivatives() {
    let model = ZarotiadisDoubleHarmonic {
        hbar: 2.5,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let system = Reduced::new(&model, model.beta, 0.65).unwrap();
    for (elements, degree) in [(2, 3), (3, 1)] {
        let mesh = Mesh::new(elements, Element::new(degree).unwrap());
        let (steps, nodes) = (mesh.steps(), 2 * mesh.steps() + 1);
        let path: Vec<f64> = (0..nodes)
            .map(|i| {
                let t = PI * i as f64 / (nodes - 1) as f64;
                -0.35 * t.cos() + 0.03 * (5.0 * t).sin()
            })
            .collect();
        for flux in [N0, N1, E] {
            for (start, end) in [(0, 1), (1, 0), (0, 0), (1, 1)] {
                let what = format!("degree {degree}: {start} {flux:?} {end}");
                let at = |k: usize, move_by: f64, sigma: f64| {
                    let mut path = path.clone();
                    path[k] += move_by;
                    let panel = |part: f64, rate: f64| PanelTime {
                        length: part / (2 * elements) as f64,
                        rate,
                    };
                    let spec = HalfRingSpec {
                        start,
                        flux,
                        end,
                        panels: [
                            panel(sigma, sigma.recip()),
                            panel(1.0 - sigma, -(1.0 - sigma).recip()),
                        ],
                    };
                    let states: Vec<_> = path.iter().map(|&x| system.states(x)).collect();
                    HalfRing::new(&mesh, &spec, system.coupling, &path, &states).unwrap()
                };
                let found = at(0, 0.0, 0.4);
                let row = |k: usize| &found.hessian[k * nodes..(k + 1) * nodes];
                for k in 0..nodes {
                    let by_node = derivative(1e-3, |t| {
                        let ring = at(k, t, 0.4);
                        let mut out = ring.gradient;
                        out.extend([ring.action, ring.momentum[0]]);
                        out
                    });
                    let what = format!("{what}, node {k}");
                    assert_all_close(row(k), &by_node[..nodes], 1e-7, &what);
                    assert_close(found.gradient[k], by_node[nodes], 1e-8, &what);
                    // A nuclear flux separates the actions of the panels, and the
                    // momentum is the difference of their derivatives.
                    if flux != E && k != steps {
                        let side = if k < steps { -1.0 } else { 1.0 };
                        assert_close(side * row(k)[steps], by_node[nodes + 1], 1e-7, &what);
                    }
                }
                let by_time = derivative(1e-3, |t| {
                    let ring = at(0, 0.0, 0.4 + t);
                    let mut out = ring.gradient;
                    out.extend([ring.action, ring.time[0], ring.momentum[0]]);
                    out
                });
                assert_all_close(&found.time_gradient, &by_time[..nodes], 1e-7, &what);
                assert_close(found.time[0], by_time[nodes], 1e-8, &what);
                assert_close(found.time[1], by_time[nodes + 1], 1e-7, &what);
                if flux != E {
                    assert_close(found.momentum[1], by_time[nodes + 2], 1e-7, &what);
                }
            }
        }
    }
}

/// The spring energy of a path depends only on its differences, and its rounding error must
/// not grow with the mesh and the position. At low temperature the action is almost flat in
/// `sigma`, and a larger error hides its maximum.
#[test]
fn springs_do_not_cancel_on_a_fine_mesh() {
    let mesh = Mesh::new(64, Element::new(5).unwrap());
    let nodes = 2 * mesh.steps() + 1;
    let straight = |slope: f64| {
        let path: Vec<f64> = (0..mesh.steps() * 2 + 1)
            .map(|i| {
                let (e, k) = (i / 5, i % 5);
                let local = 0.5 * (mesh.element.nodes[k] + 1.0);
                0.7 + slope * (e as f64 + local) / 128.0
            })
            .collect();
        let panel = |rate: f64| PanelTime {
            length: 0.5 / 128.0,
            rate,
        };
        let spec = HalfRingSpec {
            start: 0,
            flux: E,
            end: 1,
            panels: [panel(2.0), panel(-2.0)],
        };
        let free = vec![[[0.0; 3]; 2]; nodes];
        HalfRing::new(&mesh, &spec, 1.0, &path, &free).unwrap()
    };
    let rest = straight(0.0);
    assert!(rest.gradient.iter().all(|&g| g == 0.0));
    // A straight path has the energy `slope^2 / 2 t`, here in the time `t = 1/2`, and the
    // two panels change it by opposite amounts.
    let moving = straight(0.6);
    assert_close(moving.action - rest.action, 0.36, 1e-14, "action");
    assert_close(moving.time[0] - rest.time[0], 0.0, 1e-14, "slope");
}

/// `Z` of the reactant well, with both flux operators replaced by the projection on
/// its state. The primitive ring polymer with `N` beads has a closed form as well.
#[test]
fn partition_function_of_a_harmonic_well() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let primitive = 16.0 * (3.0_f64 / 16.0).asinh();
    for ((elements, degree), exponent) in [((1, 6), 3.0), ((4, 1), primitive)] {
        let problem = problem(&model, 1e-9, (elements, degree));
        let branch = Branch {
            flux: [N0, N0],
            projection: [0, 0],
        };
        let n = problem.mesh.ring_nodes();
        // The potential is harmonic on this side of the bottom.
        let bottom = -(1.0 - 1e-6) * model.x0 / problem.system.length;
        let ring = problem.ring(&branch, 0.5, vec![bottom; n]).unwrap();
        let reduction = ring.reduce(&problem.mesh, 0.0).unwrap();
        let (_, ln_measure) = ring.measure(&problem.mesh);
        let vertices = linalg::factor_spd(&reduction.hessian.concat(), 4).unwrap();
        let ln_det = reduction.log_det + vertices.log_det();
        let found = ln_measure - ring.action + 0.5 * (n as f64 * (2.0 * PI).ln() - ln_det);
        let expected = -(2.0 * exponent.sinh()).ln();
        assert_close(found, expected, 1e-9, &format!("degree {degree}"));
    }
}

#[test]
fn stationary_action_and_its_derivatives() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let problem = problem(&model, 0.5, (2, 5));
    let x_alpha = 0.3 / problem.system.length;
    for (flux, sigma) in PAIRS.into_iter().zip([0.6, 0.45, 0.5, 0.55]) {
        let branch = Branch::of_wells(flux);
        let bounds = [0, 1, 2, 3].map(|v| match (v, branch.bounds(x_alpha)[v]) {
            (0 | 2, bound) if !bound.is_pinned() => point(0.0),
            (_, bound) => bound,
        });
        let seed = problem.seed(&branch, &bounds);
        let found = problem.relax(&branch, &bounds, sigma, seed).unwrap();
        let (drift, curvature) = found
            .ring
            .drift(&found.reduction, &bounds, &found.held)
            .unwrap();
        let by_time = derivative(1e-3, |t| {
            let path = found.ring.path.clone();
            let next = problem.relax(&branch, &bounds, sigma + t, path).unwrap();
            let mut out = next.ring.path;
            out.extend([next.ring.action, next.reduction.time]);
            out
        });
        let n = drift.len();
        let what = branch.to_string();
        assert_all_close(&drift, &by_time[..n], 1e-7, &what);
        assert_close(found.reduction.time, by_time[n], 1e-7, &what);
        assert_close(curvature, by_time[n + 1], 1e-6, &what);
    }
}

/// The momentum difference at a flux vertex is minus twice the mean velocity of the path,
/// and it follows the other vertices and the imaginary time with the inner nodes at rest.
#[test]
fn momentum_at_a_flux_vertex() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let elements = 12;
    let problem = problem(&model, 0.5, (elements, 6));
    let x_alpha = 0.3 / problem.system.length;
    let branch = Branch::of_wells([N0, N1]);
    let top = summit(&problem, branch.flux, x_alpha).unwrap();
    let (steps, sigma) = (top.ring.steps(), 0.45);
    let at = |u: [f64; 4], t: f64| {
        let mut path = top.ring.path.clone();
        for (v, u) in u.iter().enumerate() {
            path[v * steps] += u;
        }
        let bounds = [0, 1, 2, 3].map(|v| point(path[v * steps]));
        problem.relax(&branch, &bounds, sigma + t, path).unwrap()
    };
    let found = at([0.0; 4], 0.0);
    let element = &problem.mesh.element;
    let n = element.degree + 1;
    // Slope of the path at the end of the element that starts at the node `first`.
    let slope = |first: usize, end: usize, time: f64| -> f64 {
        let nodes = (0..n).map(|j| found.ring.path[(first + j) % found.ring.path.len()]);
        let row = &element.derivative[end * n..(end + 1) * n];
        let length = time / (2 * elements) as f64;
        nodes.zip(row).map(|(x, d)| 2.0 / length * x * d).sum()
    };
    for (half, before, after) in [(0, 1.0 - sigma, sigma), (1, sigma, 1.0 - sigma)] {
        let vertex = 2 * half * steps;
        let momentum = found.ring.momentum(&found.reduction, half);
        let ring = found.ring.path.len();
        let velocity =
            slope((vertex + ring - n + 1) % ring, n - 1, before) + slope(vertex, 0, after);
        assert_close(momentum.value, -velocity, 1e-5, "velocity");
        let value = |s: Stationary| vec![s.ring.momentum(&s.reduction, half).value];
        for v in (0..4).filter(|&v| v != 2 * half) {
            let expected = derivative(1e-3, |t| {
                let mut u = [0.0; 4];
                u[v] = t;
                value(at(u, 0.0))
            });
            assert_close(momentum.slope[v], expected[0], 1e-7, "vertex");
        }
        let expected = derivative(1e-3, |t| value(at([0.0; 4], t)));
        assert_close(momentum.rate, expected[0], 1e-7, "time");
    }
}

#[test]
fn a_summit_is_stationary_and_the_largest_action_nearby() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for delta in [1e-4, 0.5, 3.0, 5.0] {
        let problem = problem(&model, delta, (4, 5));
        let x_alpha = 0.3 / problem.system.length;
        for flux in PAIRS {
            let top = summit(&problem, flux, x_alpha).unwrap();
            let what = format!("{} at Delta = {delta}", top.branch);
            let sigma = top.ring.sigma;
            if flux != [N0, N0] && flux != [N0, E] {
                // The reflection of the model exchanges both sides.
                assert_close(sigma, 0.5, 1e-9, &what);
            }
            let bounds = top.branch.bounds(x_alpha);
            let reduction = top.ring.reduce(&problem.mesh, 0.0).unwrap();
            assert_close(reduction.time, 0.0, 1e-7, &what);
            for v in (0..4).filter(|&v| !bounds[v].is_pinned()) {
                let x = top.ring.vertex(v);
                assert!(bounds[v].low <= x && x <= bounds[v].high, "{what}");
                if bounds[v].low < x && x < bounds[v].high {
                    assert_close(reduction.gradient[v], 0.0, 1e-7, &what);
                }
            }
            let fixed = [0, 1, 2, 3].map(|v| match v {
                0 | 2 => point(top.ring.vertex(v)),
                _ => bounds[v],
            });
            for step in [-0.02, 0.02] {
                let path = top.ring.path.clone();
                let next = problem.relax(&top.branch, &fixed, sigma + step, path);
                assert!(next.unwrap().ring.action < top.ring.action, "{what}");
            }
        }
    }
}

/// At strong coupling the vertices of two electronic flux operators slide along an orbit.
/// At a fixed imaginary time the action falls in that direction, but the largest action
/// over the imaginary time rises.
#[test]
fn electronic_flux_rests_where_the_largest_action_is_smallest() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let problem = problem(&model, 6.0, (4, 5));
    let x_alpha = 0.6 / problem.system.length;
    let top = summit(&problem, [E, E], x_alpha).unwrap();
    let vertices = top.reduction.hessian.concat();
    assert!(linalg::factor_spd(&vertices, 4).is_err());
    let steps = top.ring.steps();
    for (first, second) in [(0.02, 0.0), (0.0, 0.02), (0.02, 0.02), (0.02, -0.02)] {
        for sign in [-1.0, 1.0] {
            let mut path = top.ring.path.clone();
            path[0] += sign * first;
            path[2 * steps] += sign * second;
            let mut bounds = top.branch.bounds(x_alpha);
            (bounds[0], bounds[2]) = (point(path[0]), point(path[2 * steps]));
            let moved = problem.summit(&top.branch, &bounds, &path).unwrap();
            let rise = moved.unwrap().ring.action - top.ring.action;
            assert!(rise > 1e-6, "{first} {second} {sign}: {rise:e}");
        }
    }
}

/// At this coupling the barrier is nearly gone, and the surface lies far behind it.
#[test]
fn a_pair_of_flux_operators_may_have_no_maximum() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let problem = problem(&model, 6.0, (4, 5));
    let x_alpha = 1.15 / problem.system.length;
    assert!(summit(&problem, [N0, N0], x_alpha).is_none());
    let side = summit(&problem, [N0, E], x_alpha).unwrap();
    assert_close(side.ring.sigma, 0.626, 2e-3, "n0 e");
}

/// With the vertices free of their bounds, one branch with two electronic flux operators
/// is the golden rule.
#[test]
fn distant_bounds_give_the_golden_rule() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let delta = 1e-4;
    let problem = problem(&model, delta, (4, 5));
    let x_alpha = 10.0 / problem.system.length;
    let top = summit(&problem, [E, E], x_alpha).unwrap();
    let rules = Rules::new().unwrap();
    let value = problem
        .fluctuation(&top.branch, x_alpha, &top, &rules)
        .unwrap();
    let rate = value.rate.unwrap() * value.ln_weight.exp() / problem.system.time;
    let expected = golden_rule_analytic_rate_zr(&model, delta);
    assert_close(rate / expected, 1.0, 1e-5, "golden rule");
    // The curvature of the correlation function is that of the stationary action.
    let curvature = derivative(1e-3, |t| {
        let (path, bounds) = (top.ring.path.clone(), top.branch.bounds(x_alpha));
        let next = problem.relax(&top.branch, &bounds, 0.5 + t, path);
        vec![next.unwrap().reduction.time]
    });
    let decay = 2.0 * PI * (value.flux / value.rate.unwrap()).powi(2);
    assert_close(decay, -curvature[0], 1e-7, "curvature");
}

/// The part at a coupling of 1e-5 is a plain difference far above the rounding error. The
/// next term of the amplitude is smaller by the part itself.
#[test]
fn excursions_to_the_other_state_grow_with_the_square_of_the_coupling() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let part = |delta: f64| {
        let problem = problem(&model, delta, (4, 6));
        let point = summit(&problem, [N0, N0], 0.5).unwrap();
        let branch = Branch::on_one_state([N0, N0]).unwrap();
        problem.excursions(&branch, &point).unwrap()
    };
    let known = part(1e-5);
    assert!((1e-5..1e-3).contains(&known), "{known:e}");
    for delta in [1e-6_f64, 1e-10, 1e-20] {
        let ratio = part(delta) / known / (delta / 1e-5).powi(2);
        assert_close(ratio, 1.0, known, &format!("Delta = {delta:e}"));
    }
}

#[test]
fn crossing_of_the_diabatic_states() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let system = Reduced::new(&model, model.beta, 1.0).unwrap();
    assert_eq!(system.crossing(-1.0, 1.0), 0.0);
    // The end with the smaller gap when the crossing is outside.
    assert_eq!(system.crossing(0.2, 1.0), 0.2);
    assert_eq!(system.crossing(-1.0, -0.2), -0.2);
    // 8 x + 22.4 = 0.
    let biased = BiasedHarmonic { bias: 22.4 };
    let system = Reduced::new(&biased, 6.0, 1.0).unwrap();
    let crossing = system.crossing(-30.0, 30.0) * system.length;
    assert_close(crossing, -2.8, 1e-14, "biased");
}

#[test]
fn every_branch_belongs_to_one_set_of_equal_pairs() {
    for (symmetry, sets) in [
        (Symmetry::None, 9),
        (Symmetry::Transposition, 6),
        (Symmetry::Reflection, 4),
    ] {
        let pairs = Flux::pairs(symmetry);
        assert_eq!(pairs.len(), sets);
        assert_eq!(pairs.iter().map(|(_, count)| count).sum::<usize>(), 9);
    }
    assert_eq!(Branch::of_wells([N0, E]).to_string(), "n0-0-e-1");
}

#[test]
fn a_path_without_a_value_gives_the_reason() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let mut problem = problem(&model, 0.5, (2, 5));
    let panel = PanelTime {
        length: 0.125,
        rate: 2.0,
    };
    let spec = HalfRingSpec {
        start: 0,
        flux: N1,
        end: 0,
        panels: [panel; 2],
    };
    let path = [0.0; 21];
    let states = path.map(|x| problem.system.states(x));
    // No coupling leads from state 0 to the flux on state 1.
    let found = HalfRing::new(&problem.mesh, &spec, 0.0, &path, &states);
    assert_eq!(found.unwrap_err(), Refusal::NoAmplitude);

    let branch = Branch::of_wells([N0, N1]);
    let bounds = branch.bounds(0.1);
    let seed = problem.seed(&branch, &bounds);
    problem.max_newton_iters = 1;
    match problem.relax(&branch, &bounds, 0.5, seed) {
        Err(Refusal::NotConverged { decrement }) => assert!(decrement > problem.tolerance),
        other => panic!("{:?}", other.map(|p| p.ring.action)),
    }
}
