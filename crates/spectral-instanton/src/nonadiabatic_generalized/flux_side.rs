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
use crate::linalg;
use rgsafemath_core::{exp_certified, sin_certified};

/// Polynomial degree of the elements.
const DEGREE: usize = 8;

/// Times that show how flat the plateau is, relative to that of the rate. Before the first
/// one, particles that cross the surface and come back can still be there: for wells at 5
/// and `beta = 6` they double the value at 0.6. Bound states that tunnel back and forth
/// add a slow slope, which only the late times show.
const PLATEAU: [f64; 7] = [0.8, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2];

/// Distance to a wall over that of a well from the crossing and the time of the rate.
const RETURN: f64 = 1.3;

/// Largest part of the rate above `e_max`.
const LARGEST_TAIL: f64 = 1e-6;

/// Largest [`ExactFluxSideRate::rounding_error`]. A rate with a larger one is refused.
pub const LARGEST_ROUNDING: f64 = 0.01;

/// Largest [`ExactFluxSideRate::plateau_error`]. A rate with a larger one is refused.
///
/// With a constant slope, 10/12 of the change up to 2.2 times the time of the rate is
/// already in the rate, so about a fifth of an accepted rate can be from the slope. For
/// wells at 4 and `beta = 12` the change is 0.13 at a coupling of 3, 0.35 at 4 and 0.88
/// at 5.
pub const LARGEST_DRIFT: f64 = 0.25;

/// Options for [`exact_two_channel_flux_side_rate`]. Lengths are in units of
/// `sqrt(hbar / (m omega))`, energies in `hbar omega` and times in `1 / omega`.
#[derive(Debug, Clone, Copy)]
pub struct ExactFluxSideOptions {
    /// Position `x_alpha` of the dividing surface as a fraction of the distance between
    /// the crossing and a well.
    pub surface: f64,
    /// Smallest distance between a well and the wall behind it. Particles that come back
    /// from the wall end the plateau. Those with the energy of a barrier between wells at
    /// `x0` are back at about `2 (x0 + wall) / x0`, so the distance is at least
    /// `1.3 x0 time`, which leaves some time after the 2.2 times `time` of the plateau.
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
            wall: 52.0,
            element: 2.0,
            e_max: 20.0,
            time: 10.0,
            width: 1.5,
        }
    }
}

impl ExactFluxSideOptions {
    /// Options for [`exact_predissociation_rate`](super::exact_predissociation_rate).
    ///
    /// The dividing surface is at the minimum of the bound state and at its mirror image.
    /// Closer to the crossing it cuts through the vibrations of the bound state, which hide a
    /// small rate. Farther out it counts how the coupling mixes the states everywhere.
    pub fn for_a_bound_state() -> Self {
        Self {
            surface: 1.0,
            ..Self::default()
        }
    }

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
    /// Largest relative change of the rate between 0.8 and 2.2 times
    /// [`ExactFluxSideOptions::time`], at most [`LARGEST_DRIFT`].
    pub plateau_error: f64,
    /// Bound of the relative error of the rate from rounding, at most
    /// [`LARGEST_ROUNDING`]. It is certified for the double well and an estimate for
    /// [`exact_predissociation_rate`](super::exact_predissociation_rate).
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
    /// Elements of at most the length `step` between the walls, which are the first and the
    /// last of the `corners`. They end at all corners and at the dividing surface.
    pub(super) fn new(
        channels: &Channels,
        x_alpha: f64,
        corners: &[f64],
        step: f64,
    ) -> Result<Self, SiError> {
        let element = Element::new(DEGREE)?;
        let mut corners = [corners, &[-x_alpha, x_alpha]].concat();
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
/// strong coupling it is the slope from the bound states. When the value changes by more
/// than [`LARGEST_DRIFT`], it depends on the time at which it is read and is no rate. This
/// is so at strong coupling and low temperature.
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
/// the rate, and as [`SiError::Runtime`] a correlation function that is not positive or
/// does not settle with time, and a rate whose rounding error may be larger than
/// [`LARGEST_ROUNDING`].
pub fn exact_two_channel_flux_side_rate(
    model: &ZarotiadisDoubleHarmonic,
    delta: f64,
    opts: &ExactFluxSideOptions,
) -> Result<ExactFluxSideRate, SiError> {
    opts.check()?;
    let channels = Channels::new(model, delta);
    let beta = model.beta * channels.energy;
    let well = channels.well();
    let wall = well + opts.wall.max(RETURN * well * opts.time);
    // The potentials have a kink at the wells.
    let grid = Grid::new(
        &channels,
        opts.surface * well,
        &[-wall, -well, well, wall],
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
    settled(correlation, beta, model.omega, opts)
}

/// The correlation function of any two channels from all states of the grid at once, and the
/// lowest energy. It has no certified bound of the rounding errors.
pub(super) fn plain_correlation(
    channels: &Channels,
    beta: f64,
    x_alpha: f64,
    corners: &[f64],
    opts: &ExactFluxSideOptions,
) -> Result<(impl Fn(f64) -> f64, f64), SiError> {
    opts.check()?;
    let grid = Grid::new(channels, x_alpha, corners, opts.element)?;
    let (energies, states) = linalg::eigh(&grid.hamiltonian, grid.size)?;
    let kept = energies.partition_point(|&energy| energy < opts.e_max);
    // Projection on the products between the states.
    let mut projection = vec![0.0; kept * kept];
    for (row, share) in states.chunks(grid.size).zip(&grid.product) {
        if *share > 0.0 {
            for (left, line) in row.iter().zip(projection.chunks_mut(kept.max(1))) {
                for (total, value) in line.iter_mut().zip(row) {
                    *total += share * left * value;
                }
            }
        }
    }
    let (lowest, width) = (energies[0], opts.width);
    let correlation = move |time: f64| -> f64 {
        let mut sum = 0.0;
        for m in 0..kept {
            for n in 0..m {
                let gap = energies[m] - energies[n];
                let exponent =
                    0.5 * beta * (energies[m] + energies[n]) + 0.5 * (gap * width).powi(2);
                let element = projection[m * kept + n];
                sum += 2.0
                    * exp_certified(-exponent)
                    * gap
                    * sin_certified(gap * time)
                    * element
                    * element;
            }
        }
        sum
    };
    Ok((correlation, lowest))
}

/// The rate on the plateau of `correlation`, whose times are in units of `1 / omega`.
pub(super) fn settled(
    correlation: impl Fn(f64) -> Rounded,
    beta: f64,
    omega: f64,
    opts: &ExactFluxSideOptions,
) -> Result<ExactFluxSideRate, SiError> {
    let Rounded { rate, error } = correlation(opts.time);
    if !rate.is_normal() {
        return Err(SiError::runtime(format!(
            "the flux-side rate {:.1e} is outside the range of floating-point numbers",
            rate * omega
        )));
    }
    // At most two channels are open on each side, so the energies above the cutoff add at
    // most the integral of `2 exp(-beta E) / (2 pi)`.
    let tail = exp_certified(-beta * opts.e_max) / (PI * beta);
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
             may have changed it by {:.1e}",
            rate * omega,
            error / LARGEST_ROUNDING * omega,
            error * omega
        )));
    }
    if rate < 0.0 {
        return Err(SiError::runtime(format!(
            "the flux-side correlation function is negative, {:.1e}, so it has no plateau",
            rate * omega
        )));
    }
    let values = PLATEAU.map(|part| correlation(part * opts.time).rate);
    let lowest = values.into_iter().fold(rate, f64::min);
    let highest = values.into_iter().fold(rate, f64::max);
    let plateau_error = (highest - rate).max(rate - lowest) / rate;
    if !(plateau_error <= LARGEST_DRIFT) {
        let time = |part: f64| part * opts.time / omega;
        return Err(SiError::runtime(format!(
            "the flux-side value does not settle with time: it is {:.2e} at the time {:.3}, \
             and between {:.3} and {:.3} it goes from {:.2e} to {:.2e}",
            rate * omega,
            time(1.0),
            time(PLATEAU[0]),
            time(PLATEAU[PLATEAU.len() - 1]),
            lowest * omega,
            highest * omega
        )));
    }
    Ok(ExactFluxSideRate {
        rate_zr: rate * omega,
        plateau_error,
        rounding_error: error / rate,
    })
}
