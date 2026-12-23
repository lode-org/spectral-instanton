//! `c(0)` of every pair of flux operators against the exact correlation function.

use super::super::reference_element::Element;
use super::super::*;
use crate::linalg;

/// Product of two row-major square matrices.
fn product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for (row, target) in a.chunks(n).zip(out.chunks_mut(n)) {
        for (factor, line) in row.iter().zip(b.chunks(n)) {
            for (total, value) in target.iter_mut().zip(line) {
                *total += factor * value;
            }
        }
    }
    out
}

/// The model for `hbar = m = omega = 1` on nodal polynomials between walls at -7 and 7.
/// The elements end at the kinks of the potentials and at the dividing surface.
struct Exact {
    size: usize,
    energies: Vec<f64>,
    /// Eigenvector `k` in column `k`.
    states: Vec<f64>,
    hamiltonian: Vec<f64>,
    /// Diagonal of the projection on the reactants.
    reactant: Vec<f64>,
}

impl Exact {
    fn new(model: &ZarotiadisDoubleHarmonic, delta: f64, x_alpha: f64) -> Self {
        let element = Element::new(8).unwrap();
        let (degree, nodes) = (element.degree, element.degree + 1);
        let mut edges: Vec<f64> = (-7..=7).map(f64::from).collect();
        edges.retain(|x| x.abs() > x_alpha);
        edges.extend([-x_alpha, x_alpha]);
        edges.sort_by(f64::total_cmp);
        edges.dedup();
        let n = (edges.len() - 1) * degree + 1;
        let (mut position, mut weight) = (vec![0.0; n], vec![0.0; n]);
        // Part of the weight on the left of the surface of each diabatic state.
        let mut left = [vec![0.0; n], vec![0.0; n]];
        let mut stiffness = vec![0.0; n * n];
        for (e, edge) in edges.windows(2).enumerate() {
            let half = 0.5 * (edge[1] - edge[0]);
            for i in 0..nodes {
                let a = e * degree + i;
                position[a] = edge[0] + half * (element.nodes[i] + 1.0);
                weight[a] += half * element.weights[i];
                for (part, surface) in left.iter_mut().zip([x_alpha, -x_alpha]) {
                    if edge[1] <= surface {
                        part[a] += half * element.weights[i];
                    }
                }
                for j in 0..nodes {
                    stiffness[a * n + e * degree + j] += element.stiffness[i * nodes + j] / half;
                }
            }
        }
        // The end nodes are the walls.
        let inner = n - 2;
        let size = 2 * inner;
        let mut hamiltonian = vec![0.0; size * size];
        let mut reactant = vec![0.0; size];
        for i in 0..inner {
            let x = position[i + 1];
            for (s, value) in [model.v0_jet(x).0, model.v1_jet(x).0]
                .into_iter()
                .enumerate()
            {
                let row = s * inner + i;
                for j in 0..inner {
                    let norm = (weight[i + 1] * weight[j + 1]).sqrt();
                    hamiltonian[row * size + s * inner + j] =
                        0.5 * stiffness[(i + 1) * n + j + 1] / norm;
                }
                hamiltonian[row * (size + 1)] += value;
                hamiltonian[row * size + (1 - s) * inner + i] = delta;
                reactant[row] = left[s][i + 1] / weight[i + 1];
            }
        }
        let (energies, states) = linalg::eigh(&hamiltonian, size).unwrap();
        Self {
            size,
            energies,
            states,
            hamiltonian,
            reactant,
        }
    }

    /// `K P K` for the propagator `K` of the imaginary time `time` and a diagonal `P`.
    fn around(&self, time: f64, projection: &[f64]) -> Vec<f64> {
        let n = self.size;
        let mut right = vec![0.0; n * n];
        for (i, row) in self.states.chunks(n).enumerate() {
            for (k, value) in row.iter().enumerate() {
                right[k * n + i] = value * (-time * self.energies[k]).exp();
            }
        }
        let propagator = product(&self.states, &right, n);
        let mut projected = propagator.clone();
        for (row, p) in projected.chunks_mut(n).zip(projection) {
            row.iter_mut().for_each(|v| *v *= p);
        }
        product(&propagator, &projected, n)
    }

    /// `-tr[A K P_R K A' K P_P K]`, where the flux operators `i A` are the parts of
    /// `i [H, P_R]` on one state or between the two.
    fn correlation(&self, flux: [Flux; 2], reactant_time: f64, product_time: f64) -> f64 {
        let n = self.size;
        let part = |flux: Flux| -> Vec<f64> {
            let side = |a: usize| usize::from(a >= n / 2);
            (0..n * n)
                .map(|k| {
                    let (a, b) = (k / n, k % n);
                    let belongs = match flux {
                        Flux::Nuclear(s) => side(a) == s && side(b) == s,
                        Flux::Electronic => side(a) != side(b),
                    };
                    if belongs {
                        self.hamiltonian[k] * (self.reactant[b] - self.reactant[a])
                    } else {
                        0.0
                    }
                })
                .collect()
        };
        let products: Vec<f64> = self.reactant.iter().map(|p| 1.0 - p).collect();
        let first = product(
            &part(flux[0]),
            &self.around(0.5 * reactant_time, &self.reactant),
            n,
        );
        let second = product(
            &part(flux[1]),
            &self.around(0.5 * product_time, &products),
            n,
        );
        -(0..n * n)
            .map(|k| first[k] * second[k % n * n + k / n])
            .sum::<f64>()
    }
}

/// Sum over the paths at one position of the dividing surface.
fn paths(model: &ZarotiadisDoubleHarmonic, delta: f64, x_alpha: f64) -> GeneralizedNaRate {
    let opts = GeneralizedLobattoOptions {
        xa_grid: vec![x_alpha],
        refine_xa: false,
        ..Default::default()
    };
    lobatto_generalized_na_rate(model, model.beta, delta, &opts).unwrap()
}

/// The reason for the cost of a distant surface. The exact correlation function at strong
/// coupling is smallest at the crossing and rises away from it. The expansion around the
/// paths misses this rise.
#[test]
fn the_expansion_misses_the_rise_of_the_correlation_function_away_from_the_crossing() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let [near, far] = [0.0, 1.2].map(|x_alpha| {
        let exact = Exact::new(&model, 3.0, x_alpha);
        let half = 0.5 * model.beta;
        let sum: f64 = Flux::pairs(Symmetry::Reflection)
            .into_iter()
            .map(|(flux, count)| count as f64 * exact.correlation(flux, half, half))
            .sum();
        [sum, paths(&model, 3.0, x_alpha).c0_total]
    });
    let [exact, expansion] = [far[0] / near[0], far[1] / near[1]];
    assert!(exact > 1.5 && expansion < 1.05, "{exact} {expansion}");
}

/// The sum over the paths of a pair, at the imaginary time of the largest one.
#[test]
fn every_pair_of_flux_operators_is_near_the_exact_correlation_function() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    // The path on one state is nearly all of `c(0)` in the first case.
    for (delta, x_alpha, error) in [
        (1e-4, 0.05, 0.01),
        (1e-2, 0.5, 0.01),
        (0.5, 0.0, 0.01),
        (0.5, 0.5, 0.01),
        (3.0, 0.5, 0.1),
    ] {
        let found = paths(&model, delta, x_alpha);
        let exact = Exact::new(&model, delta, x_alpha);
        for (flux, _) in Flux::pairs(Symmetry::Reflection) {
            let of_pair = || found.paths.iter().filter(|p| p.branch.flux == flux);
            let largest = of_pair().max_by(|a, b| a.c0_zr.total_cmp(&b.c0_zr));
            let Some(largest) = largest else {
                assert!(x_alpha == 0.0 && flux.contains(&Flux::Electronic));
                continue;
            };
            let sum: f64 = of_pair().map(|p| p.c0_zr).sum();
            let expected = exact.correlation(flux, largest.tau, model.beta - largest.tau);
            assert!(
                (sum / expected - 1.0).abs() < error,
                "Delta = {delta}, x_alpha = {x_alpha}, {flux:?}: {sum:e} against {expected:e}"
            );
        }
    }
}
