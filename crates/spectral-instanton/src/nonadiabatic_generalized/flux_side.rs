//! Exact rate of the two-channel model with all energies.
//!
//! The time integral of the flux correlation function up to the time `t` is the flux-side
//! correlation function (Miller, Schwartz and Tromp, J. Chem. Phys. 79, 4889 (1983),
//! doi:10.1063/1.445581). With the projection `P` on the products, the states between two
//! hard walls and `hbar = 1` it is
//! ```text
//! C(t) = sum_mn exp(-beta (E_m + E_n) / 2) (E_m - E_n) sin((E_m - E_n) t) |P_mn|^2.
//! ```
//! It is `k Z_R` from the time at which the particles have left the crossing to the time
//! at which they come back from the walls.
//!
//! The scattering rate has only the energies above the asymptotes. The coupling lowers the
//! adiabatic surface behind the wells below them, and the states that are bound there
//! belong to this rate too. They tunnel back and forth, so `C(t)` keeps a small slope.

use super::flux_states::{FluxStates, Rounded, Times};
use super::reference_element::Element;
use super::scattering::Channels;
use super::{ZarotiadisDoubleHarmonic, PI};
use crate::error::SiError;

/// Polynomial degree of the elements.
const DEGREE: usize = 8;

/// Times that show how flat the plateau is, relative to that of the rate.
const PLATEAU: [f64; 4] = [0.6, 0.8, 1.2, 1.4];

/// Largest part of the rate above `e_max`.
const LARGEST_TAIL: f64 = 1e-6;

/// Largest [`ExactFluxSideRate::rounding_error`]. A rate with a larger one is refused.
pub const LARGEST_ROUNDING: f64 = 0.01;

/// Options for [`exact_two_channel_flux_side_rate`]. Lengths are in units of
/// `sqrt(hbar / (m omega))`, energies in `hbar omega` and times in `1 / omega`.
#[derive(Debug, Clone, Copy)]
pub struct ExactFluxSideOptions {
    /// Position `x_alpha` of the dividing surface as a fraction of the distance between
    /// the crossing and a well.
    pub surface: f64,
    /// Distance between a well and the wall behind it. Particles that come back from the
    /// wall end the plateau.
    pub wall: f64,
    /// Largest length of an element of degree 8.
    pub element: f64,
    /// Energy below which the states are in the sum.
    pub e_max: f64,
    /// Time of the rate.
    pub time: f64,
    /// Standard deviation of the Gaussian average over the time.
    pub width: f64,
}

impl Default for ExactFluxSideOptions {
    fn default() -> Self {
        Self {
            surface: 0.25,
            wall: 26.0,
            element: 2.0,
            e_max: 20.0,
            time: 10.0,
            width: 1.5,
        }
    }
}

impl ExactFluxSideOptions {
    fn check(&self) -> Result<(), SiError> {
        let positive = [self.wall, self.element, self.e_max, self.time];
        let not_negative = [self.surface, self.width];
        if positive.iter().all(|v| v.is_finite() && *v > 0.0)
            && not_negative.iter().all(|v| v.is_finite() && *v >= 0.0)
        {
            Ok(())
        } else {
            Err(SiError::value(
                "wall, element, e_max and time must be positive, surface and width not negative",
            ))
        }
    }
}

/// Output of [`exact_two_channel_flux_side_rate`].
#[derive(Debug, Clone, Copy)]
pub struct ExactFluxSideRate {
    /// Rate times the reactant partition function.
    pub rate_zr: f64,
    /// Largest relative change of the rate between 0.6 and 1.4 times
    /// [`ExactFluxSideOptions::time`].
    pub plateau_error: f64,
    /// Bound of the relative error of the rate from rounding, at most
    /// [`LARGEST_ROUNDING`].
    pub rounding_error: f64,
}

/// The two diabatic states between hard walls on the nodes of Lobatto elements, for
/// `hbar = m = omega = 1`.
pub(super) struct Grid {
    /// Number of basis functions. The first half of them is on state 0.
    pub(super) size: usize,
    /// Row-major Hamiltonian.
    pub(super) hamiltonian: Vec<f64>,
    /// Diagonal of the projection on the products, which are state 0 on the right of
    /// `x_alpha` and state 1 on the right of `-x_alpha`.
    pub(super) product: Vec<f64>,
}

impl Grid {
    /// Elements of at most the length `step` between walls at `-wall` and `wall`. They end
    /// at the wells, where the potentials have a kink, and at the dividing surface.
    pub(super) fn new(
        channels: &Channels,
        x_alpha: f64,
        wall: f64,
        step: f64,
    ) -> Result<Self, SiError> {
        let element = Element::new(DEGREE)?;
        let well = channels.well();
        let mut corners = [-wall, -well, -x_alpha, x_alpha, well, wall];
        corners.sort_by(f64::total_cmp);
        let mut edges = vec![corners[0]];
        for ends in corners.windows(2) {
            let length = ends[1] - ends[0];
            let count = (length / step).ceil() as usize;
            edges.extend((1..=count).map(|i| ends[0] + length * i as f64 / count as f64));
        }

        let last = (edges.len() - 1) * DEGREE;
        let (mut position, mut weight) = (vec![0.0; last + 1], vec![0.0; last + 1]);
        // Part of the weight on the right of the surface of each state.
        let mut right = [vec![0.0; last + 1], vec![0.0; last + 1]];
        for (e, edge) in edges.windows(2).enumerate() {
            let centre = 0.5 * (edge[0] + edge[1]);
            let half = 0.5 * (edge[1] - edge[0]);
            for i in 0..=DEGREE {
                let a = e * DEGREE + i;
                position[a] = centre + half * element.nodes[i];
                weight[a] += half * element.weights[i];
                for (part, surface) in right.iter_mut().zip([x_alpha, -x_alpha]) {
                    if centre > surface {
                        part[a] += half * element.weights[i];
                    }
                }
            }
        }

        // The wave functions vanish on the walls, which are the first and the last node.
        let inner = last - 1;
        let size = 2 * inner;
        let mut hamiltonian = vec![0.0; size * size];
        for (e, edge) in edges.windows(2).enumerate() {
            for i in 0..=DEGREE {
                for j in 0..=DEGREE {
                    let (a, b) = (e * DEGREE + i, e * DEGREE + j);
                    if [a, b].iter().any(|&node| node == 0 || node == last) {
                        continue;
                    }
                    let stiffness = element.stiffness[i * (DEGREE + 1) + j] / (edge[1] - edge[0]);
                    for state in [0, inner] {
                        hamiltonian[(state + a - 1) * size + state + b - 1] +=
                            stiffness / (weight[a] * weight[b]).sqrt();
                    }
                }
            }
        }
        let mut product = vec![0.0; size];
        for a in 1..last {
            let potentials = channels.potentials(position[a]);
            for state in 0..2 {
                let row = state * inner + a - 1;
                hamiltonian[row * (size + 1)] += potentials[state];
                hamiltonian[row * size + (1 - state) * inner + a - 1] = channels.coupling;
                product[row] = right[state][a] / weight[a];
            }
        }
        Ok(Self {
            size,
            hamiltonian,
            product,
        })
    }
}

/// Exact rate `k Z_R` with all energies from the plateau of the flux-side correlation
/// function.
///
/// The default options are for the temperatures of deep tunnelling. The error at weak
/// coupling, about 0.1 %, is from slow particles that have not left the crossing. At
/// strong coupling it is the slope from the bound states. A large
/// [`plateau_error`](ExactFluxSideRate::plateau_error) means that there is no plateau, and
/// then the value is no rate.
///
/// The sum is quadratic in the small flux through the barrier, so a rate far below the
/// thermal flux is lost in rounding errors. Their bound is certified: every state has its
/// exact residual, and a Cholesky factorization proves that none is missing. The limit is
/// at a rate of about `1e-20 omega` for the default options and `beta = 6`. Below it,
/// [`exact_two_channel_scattering_rate`](super::exact_two_channel_scattering_rate) is the
/// exact reference: at weak coupling hardly any energy is below the asymptotes.
///
/// # Errors
///
/// Options outside their range, a cutoff `e_max` that may leave out more than `1e-6` of
/// the rate, a correlation function that is not positive, and as [`SiError::Runtime`] a
/// rate whose rounding error may be larger than [`LARGEST_ROUNDING`].
pub fn exact_two_channel_flux_side_rate(
    model: &ZarotiadisDoubleHarmonic,
    delta: f64,
    opts: &ExactFluxSideOptions,
) -> Result<ExactFluxSideRate, SiError> {
    opts.check()?;
    let channels = Channels::new(model, delta);
    let beta = model.beta * channels.energy;
    let well = channels.well();
    let grid = Grid::new(
        &channels,
        opts.surface * well,
        well + opts.wall,
        opts.element,
    )?;
    // State 1 is the mirror image of state 0.
    let inner = grid.size / 2;
    let diabatic: Vec<f64> = grid
        .hamiltonian
        .chunks(grid.size)
        .take(inner)
        .flat_map(|row| &row[..inner])
        .copied()
        .collect();
    let states = FluxStates::new(
        &diabatic,
        DEGREE,
        channels.coupling,
        &grid.product[..inner],
        opts.e_max,
    )?;
    let correlation = |time: f64| {
        let times = Times {
            mean: time,
            width: opts.width,
        };
        states.correlation(beta, times)
    };
    let Rounded { rate, error } = correlation(opts.time);
    if !rate.is_normal() {
        return Err(SiError::runtime(format!(
            "the flux-side rate {:.1e} is outside the range of floating-point numbers",
            rate * model.omega
        )));
    }
    // At most two channels are open on each side, so the energies above the cutoff add at
    // most the integral of `2 exp(-beta E) / (2 pi)`.
    let tail = (-beta * opts.e_max).exp() / (PI * beta);
    if !(tail <= LARGEST_TAIL * rate.abs()) {
        return Err(SiError::value(format!(
            "the flux-side correlation function is {rate:e}, and the energies above e_max = {} \
             add up to {tail:e}",
            opts.e_max
        )));
    }
    if !(error <= LARGEST_ROUNDING * rate.abs()) {
        return Err(SiError::runtime(format!(
            "the flux-side rate {:.1e} is below its rounding limit {:.1e}, because rounding \
             may have changed it by {:.1e}; the scattering rate has no such limit",
            rate * model.omega,
            error / LARGEST_ROUNDING * model.omega,
            error * model.omega
        )));
    }
    if rate < 0.0 {
        return Err(SiError::runtime(format!(
            "the flux-side correlation function is negative, {:.1e}, so it has no plateau",
            rate * model.omega
        )));
    }
    let changes = PLATEAU.map(|part| (correlation(part * opts.time).rate / rate - 1.0).abs());
    Ok(ExactFluxSideRate {
        rate_zr: rate * model.omega,
        plateau_error: changes.into_iter().fold(0.0, f64::max),
        rounding_error: error / rate,
    })
}
