//! Exact scattering rate of the two-channel model.
//!
//! The coupled equations `psi'' = W psi` are propagated as logarithmic
//! derivatives over sectors (Manolopoulos, J. Chem. Phys. 85, 6425 (1986),
//! doi:10.1063/1.451472). Lengths are in units of `sqrt(hbar / (m omega))` and
//! energies in units of `hbar omega`, so `W = 2 (V - E)`.

use rgsafemath_core::exact_sum_f64;

use super::mat2::{add2x2, inv2x2, mul2x2, neg2x2, scale2x2, sub2x2, transpose2x2, Mat2};
use super::{GeneralizedNaModel, ZarotiadisDoubleHarmonic, PI};
use crate::error::SiError;
use crate::linalg;
use crate::quad::gauss_legendre_rule;

/// Largest part of the thermal integral above `u_max`.
const LARGEST_TAIL: f64 = 1e-12;

/// Options for [`exact_two_channel_scattering_rate`].
#[derive(Debug, Clone, Copy)]
pub struct ExactScatteringOptions {
    /// Distance of the outer boundaries from the crossing, in units of
    /// `sqrt(hbar / (m omega))`. At least 6 of these units lie behind each well.
    pub x_max: f64,
    /// Sectors on each side behind the wells.
    pub sectors_outer: usize,
    /// Sectors between the wells.
    pub sectors_inner: usize,
    /// Upper end of the integral over `u = sqrt(E / (hbar omega))`.
    pub u_max: f64,
    /// Intervals of this integral.
    pub u_panels: usize,
    /// Gauss--Legendre nodes in each interval.
    pub u_gl_order: usize,
}

impl Default for ExactScatteringOptions {
    fn default() -> Self {
        Self {
            x_max: 12.0,
            sectors_outer: 120,
            sectors_inner: 240,
            u_max: 14.0,
            u_panels: 14,
            u_gl_order: 24,
        }
    }
}

/// Model with lengths in `sqrt(hbar / (m omega))` and energies in `hbar omega`.
pub(super) struct Channels<'a> {
    model: &'a dyn GeneralizedNaModel,
    pub(super) length: f64,
    /// Unit of energy.
    pub(super) energy: f64,
    pub(super) coupling: f64,
    /// Distance of the wells from the crossing.
    well: f64,
}

impl<'a> Channels<'a> {
    pub(super) fn new(model: &'a ZarotiadisDoubleHarmonic, delta: f64) -> Self {
        let mut own = Self::in_units_of(model, model.omega, delta);
        own.well = model.x0 / own.length;
        own
    }

    /// With the frequency `omega` for the units and the guess for the reactant well.
    pub(super) fn in_units_of(model: &'a dyn GeneralizedNaModel, omega: f64, delta: f64) -> Self {
        let energy = model.hbar() * omega;
        let length = (model.hbar() / (model.mass() * omega)).sqrt();
        Self {
            model,
            length,
            energy,
            coupling: delta / energy,
            well: model.x_reactant_guess().abs() / length,
        }
    }

    /// Distance of the wells from the crossing.
    pub(super) fn well(&self) -> f64 {
        self.well
    }

    pub(super) fn potentials(&self, x: f64) -> [f64; 2] {
        let x = x * self.length;
        [
            self.model.v0_jet(x).0 / self.energy,
            self.model.v1_jet(x).0 / self.energy,
        ]
    }

    /// `W(x) = 2 (V(x) - energy)`.
    fn wave_matrix(&self, x: f64, energy: f64) -> Mat2 {
        let [v0, v1] = self.potentials(x);
        let coupling = 2.0 * self.coupling;
        [
            [2.0 * (v0 - energy), coupling],
            [coupling, 2.0 * (v1 - energy)],
        ]
    }

    /// Adiabatic energies at `x`, and the states as columns.
    pub(super) fn adiabatic(&self, x: f64) -> ([f64; 2], Mat2) {
        adiabatic(self.potentials(x), self.coupling)
    }

    /// Sector ends. The wells, where the potentials have a kink, are among them.
    fn edges(&self, opts: &ExactScatteringOptions) -> Vec<f64> {
        let x0 = self.well();
        let x_max = opts.x_max.max(x0 + 6.0);
        let mut out = vec![-x_max];
        for (from, to, sectors) in [
            (-x_max, -x0, opts.sectors_outer),
            (-x0, x0, opts.sectors_inner),
            (x0, x_max, opts.sectors_outer),
        ] {
            out.extend((1..=sectors).map(|i| from + (to - from) * i as f64 / sectors as f64));
        }
        out
    }
}

/// Adiabatic energies of two coupled potentials, and the states as columns.
pub(super) fn adiabatic([v0, v1]: [f64; 2], coupling: f64) -> ([f64; 2], Mat2) {
    let half_gap = 0.5 * (v0 - v1);
    let r = rgsafemath_core::hypot_certified(half_gap, coupling);
    let (a, b) = if half_gap >= 0.0 {
        (coupling, -(half_gap + r))
    } else {
        (r - half_gap, -coupling)
    };
    let norm = rgsafemath_core::hypot_certified(a, b);
    let (c, s) = (a / norm, b / norm);
    let mean = 0.5 * (v0 + v1);
    ([mean - r, mean + r], [[c, -s], [s, c]])
}

/// Logarithmic derivatives of an interval,
/// `-psi'(left) = y1 psi(left) + y2 psi(right)` and
/// `psi'(right) = y3 psi(left) + y4 psi(right)`.
#[derive(Clone, Copy)]
struct SectorLogDeriv {
    y1: Mat2,
    y2: Mat2,
    y3: Mat2,
    y4: Mat2,
}

/// Star product of two adjacent intervals (Redheffer, J. Math. and Phys. 39, 269 (1960),
/// doi:10.1002/sapm1960391269).
fn redheffer_compose(a: SectorLogDeriv, b: SectorLogDeriv) -> Option<SectorLogDeriv> {
    let inv = inv2x2(add2x2(a.y4, b.y1))?;
    let a2_inv = mul2x2(a.y2, inv);
    let b3_inv = mul2x2(b.y3, inv);
    Some(SectorLogDeriv {
        y1: sub2x2(a.y1, mul2x2(a2_inv, a.y3)),
        y2: neg2x2(mul2x2(a2_inv, b.y2)),
        y3: neg2x2(mul2x2(b3_inv, a.y3)),
        y4: sub2x2(b.y4, mul2x2(b3_inv, b.y2)),
    })
}

/// `z coth(z)` and `z / sinh(z)` as functions of `z^2`. Negative arguments give
/// `|z| cot(|z|)` and `|z| / sin(|z|)`.
fn constant_wave(z2: f64) -> (f64, f64) {
    if z2.abs() < 1e-3 {
        (
            1.0 + z2 * (1.0 / 3.0 - z2 * (1.0 / 45.0 - z2 * (2.0 / 945.0))),
            1.0 - z2 * (1.0 / 6.0 - z2 * (7.0 / 360.0 - z2 * (31.0 / 15120.0))),
        )
    } else if z2 > 0.0 {
        let z = z2.sqrt();
        (
            z / rgsafemath_core::tanh_certified(z),
            -2.0 * z * rgsafemath_core::exp_certified(-z)
                / rgsafemath_core::expm1_certified(-2.0 * z),
        )
    } else {
        let z = (-z2).sqrt();
        (
            z / rgsafemath_core::tan_certified(z),
            z / rgsafemath_core::sin_certified(z),
        )
    }
}

/// One sector: two half sectors with the diagonal of `W` at its centre as the
/// constant reference and Simpson weights for the rest.
fn manolopoulos_sector(
    channels: &Channels,
    energy: f64,
    xa: f64,
    xb: f64,
) -> Option<SectorLogDeriv> {
    let h = 0.5 * (xb - xa);
    let centre = channels.wave_matrix(0.5 * (xa + xb), energy);
    let mut own = [[0.0; 2]; 2];
    let mut cross = [[0.0; 2]; 2];
    for c in 0..2 {
        let (diagonal, off) = constant_wave(centre[c][c] * h * h);
        own[c][c] = diagonal / h;
        cross[c][c] = -off / h;
    }
    let rest = |x: f64| {
        let mut q = channels.wave_matrix(x, energy);
        for c in 0..2 {
            q[c][c] -= centre[c][c];
        }
        q
    };
    let end = |x: f64| add2x2(own, scale2x2(h / 3.0, rest(x)));
    let coupling = [[0.0, centre[0][1]], [centre[1][0], 0.0]];
    let identity = [[1.0, 0.0], [0.0, 1.0]];
    let inverse = inv2x2(sub2x2(identity, scale2x2(h * h / 6.0, coupling)))?;
    let middle = add2x2(own, scale2x2(2.0 * h / 3.0, mul2x2(inverse, coupling)));
    let left = SectorLogDeriv {
        y1: end(xa),
        y2: cross,
        y3: cross,
        y4: middle,
    };
    let right = SectorLogDeriv {
        y1: middle,
        y2: cross,
        y3: cross,
        y4: end(xb),
    };
    redheffer_compose(left, right)
}

/// Cumulative reaction probability at the scattering energy `energy`.
///
/// It is zero at energies that are not positive, where no channel is open.
pub fn two_channel_cumulative_reaction_prob(
    model: &ZarotiadisDoubleHarmonic,
    delta: f64,
    energy: f64,
    opts: &ExactScatteringOptions,
) -> Result<f64, SiError> {
    let channels = Channels::new(model, delta);
    reaction_probability(&channels, energy / channels.energy, &channels.edges(opts))
}

fn reaction_probability(channels: &Channels, energy: f64, edges: &[f64]) -> Result<f64, SiError> {
    if !(energy > 0.0) {
        return Ok(0.0);
    }
    let end = |x: f64| {
        channels
            .adiabatic(x)
            .0
            .map(|value| End::constant(value, energy))
    };
    transmission(
        channels,
        energy,
        edges,
        [end(edges[0]), end(edges[edges.len() - 1])],
    )
}

/// A channel beyond the end of the last sector.
#[derive(Clone, Copy)]
enum End {
    /// A plane wave with this square of its wave number.
    Open(f64),
    /// A wave that decays outwards with this rate.
    Closed(f64),
}

impl End {
    /// In a constant potential with this value.
    fn constant(value: f64, energy: f64) -> Self {
        let square = 2.0 * (energy - value);
        if square > 0.0 {
            Self::Open(square)
        } else {
            Self::Closed(square.abs().sqrt())
        }
    }
}

/// Sum of the transmission probabilities over the channels that are open in `ends`, the
/// adiabatic states on the left and on the right.
fn transmission(
    channels: &Channels,
    energy: f64,
    edges: &[f64],
    ends: [[End; 2]; 2],
) -> Result<f64, SiError> {
    let singular = || SiError::runtime("a sector of the scattering problem is singular");
    let mut total: Option<SectorLogDeriv> = None;
    for w in edges.windows(2) {
        let sector = manolopoulos_sector(channels, energy, w[0], w[1]).ok_or_else(singular)?;
        total = Some(match total {
            Some(before) => redheffer_compose(before, sector).ok_or_else(singular)?,
            None => sector,
        });
    }
    let total = total.ok_or_else(|| SiError::value("the scattering problem needs a sector"))?;

    // In the adiabatic states at the two ends a channel is a plane wave when it is
    // open, and decays outwards when it is closed. With an incoming wave of
    // amplitude 1 from the left in channel l, the outgoing amplitudes a and b obey
    //   (y1 + z_left) a + y2 b  = -(y1 + i k_left) e_l,
    //   y3 a + (y4 + z_right) b = -y3 e_l,
    // with z = -i k for an open and z = kappa for a closed channel.
    let (_, q_left) = channels.adiabatic(edges[0]);
    let (_, q_right) = channels.adiabatic(edges[edges.len() - 1]);
    let turn = |a: &Mat2, y: Mat2, b: &Mat2| mul2x2(mul2x2(transpose2x2(*a), y), *b);
    let blocks = [
        [
            turn(&q_left, total.y1, &q_left),
            turn(&q_left, total.y2, &q_right),
        ],
        [
            turn(&q_right, total.y3, &q_left),
            turn(&q_right, total.y4, &q_right),
        ],
    ];

    // Real form of the complex equations: real parts first, then imaginary parts.
    const N: usize = 4;
    let mut matrix = [0.0; 4 * N * N];
    let mut incoming = [0.0; 2 * N * 2];
    for i in 0..N {
        for j in 0..N {
            let y = blocks[i / 2][j / 2][i % 2][j % 2];
            matrix[i * 2 * N + j] = y;
            matrix[(N + i) * 2 * N + N + j] = y;
            if j < 2 {
                incoming[i * 2 + j] = -y;
            }
        }
        match ends[i / 2][i % 2] {
            End::Open(square) => {
                let k = square.sqrt();
                matrix[i * 2 * N + N + i] += k;
                matrix[(N + i) * 2 * N + i] -= k;
                if i < 2 {
                    incoming[(N + i) * 2 + i] -= k;
                }
            }
            End::Closed(k) => {
                matrix[i * 2 * N + i] += k;
                matrix[(N + i) * 2 * N + N + i] += k;
            }
        }
    }
    let outgoing = linalg::solve_columns(&matrix, 2 * N, &incoming, 2)?;
    let mut probability = 0.0;
    for (l, from) in ends[0].iter().enumerate() {
        for (r, to) in ends[1].iter().enumerate() {
            if let (End::Open(from), End::Open(to)) = (from, to) {
                let (re, im) = (outgoing[(2 + r) * 2 + l], outgoing[(N + 2 + r) * 2 + l]);
                probability += (re * re + im * im) * (to / from).sqrt();
            }
        }
    }
    Ok(probability)
}

/// How far the upper surface goes on beyond an end, and its sectors there.
const BEYOND: f64 = 6.0;
const SECTORS_BEYOND: usize = 60;

/// Two sides between which a particle passes on the lower adiabatic surface. This surface is
/// constant beyond them. The upper one goes on without a coupling to it, and is closed.
pub(super) struct OpenEnds<'a> {
    channels: &'a Channels<'a>,
    edges: Vec<f64>,
}

impl<'a> OpenEnds<'a> {
    /// With sectors of at most the length `sector` between the two `ends`.
    pub(super) fn new(channels: &'a Channels<'a>, ends: [f64; 2], sector: f64) -> Self {
        let length = ends[1] - ends[0];
        let count = (length / sector).ceil();
        let place = |i: usize| ends[0] + length * i as f64 / count;
        Self {
            channels,
            edges: (0..=count as usize).map(place).collect(),
        }
    }

    fn ends(&self) -> [f64; 2] {
        [self.edges[0], self.edges[self.edges.len() - 1]]
    }

    /// Energy from which on a particle can pass.
    pub(super) fn lowest(&self) -> f64 {
        let [left, right] = self.ends().map(|x| self.channels.adiabatic(x).0[0]);
        left.max(right)
    }

    /// Probability of a passage.
    pub(super) fn probability(&self, energy: f64) -> Result<f64, SiError> {
        if !(energy > self.lowest()) {
            return Ok(0.0);
        }
        let [left, right] = self.ends();
        let end = |x: f64, side: f64| {
            let lower = End::constant(self.channels.adiabatic(x).0[0], energy);
            [lower, End::Closed(self.decay(x, side, energy))]
        };
        let ends = [end(left, -1.0), end(right, 1.0)];
        transmission(self.channels, energy, &self.edges, ends)
    }

    /// Rate at which the wave on the upper surface decays from `x` outwards.
    fn decay(&self, x: f64, side: f64, energy: f64) -> f64 {
        let step = BEYOND / SECTORS_BEYOND as f64;
        let place = |i: usize| x + side * step * i as f64;
        let excess = |x: f64| 2.0 * (self.channels.adiabatic(x).0[1] - energy);
        // A wall where the energy is still above the surface.
        let last = excess(place(SECTORS_BEYOND));
        let mut decay = if last > 0.0 {
            last.sqrt()
        } else {
            f64::MAX.sqrt()
        };
        for i in (0..SECTORS_BEYOND).rev() {
            let (inner, outer) = (place(i), place(i + 1));
            let half = 0.5 * step;
            let centre = excess(0.5 * (inner + outer));
            let (diagonal, off) = constant_wave(centre * half * half);
            let (own, cross) = (diagonal / half, off / half);
            let through = |own: f64, next: f64| own - cross * cross / next;
            let end = |x: f64| own + half / 3.0 * (excess(x) - centre);
            let middle = through(own, end(outer) + decay);
            decay = through(end(inner), own + middle);
        }
        decay
    }
}

/// Exact thermal rate `k Z_R = int_0^inf exp(-beta E) N(E) dE / (2 pi hbar)`.
///
/// It has the energies above the asymptotes.
/// [`exact_two_channel_flux_side_rate`](super::exact_two_channel_flux_side_rate) also has
/// those of the bound states below them.
///
/// # Errors
///
/// A singular sector, or a cutoff `u_max` that leaves out more than `1e-12` of the
/// integral. At most two channels are open on each side, so `N(E) <= 2` bounds the
/// part above the cutoff.
pub fn exact_two_channel_scattering_rate(
    model: &ZarotiadisDoubleHarmonic,
    delta: f64,
    opts: &ExactScatteringOptions,
) -> Result<f64, SiError> {
    let channels = Channels::new(model, delta);
    let edges = channels.edges(opts);
    let beta = model.beta * channels.energy;
    let rule = gauss_legendre_rule(opts.u_gl_order)?;
    let half = 0.5 * opts.u_max / opts.u_panels as f64;
    let mut terms = Vec::with_capacity(opts.u_panels * opts.u_gl_order);
    for panel in 0..opts.u_panels {
        let centre = (2 * panel + 1) as f64 * half;
        for (x, w) in rule.nodes.iter().zip(&rule.weights) {
            let u = centre + half * x;
            let weight = 2.0 * half * w * u * rgsafemath_core::exp_certified(-beta * u * u);
            if weight > 0.0 {
                terms.push(weight * reaction_probability(&channels, u * u, &edges)?);
            }
        }
    }
    let integral = exact_sum_f64(&terms);
    let tail = 2.0 * rgsafemath_core::exp_certified(-beta * opts.u_max * opts.u_max) / beta;
    if !(tail <= LARGEST_TAIL * integral) {
        return Err(SiError::value(format!(
            "u_max = {} leaves out up to {:.1e} of the thermal integral",
            opts.u_max,
            tail / integral
        )));
    }
    Ok(integral * model.omega / (2.0 * PI))
}
