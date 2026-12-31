//! Lower adiabatic surface of two diabatic states and the thermal rate on it.
//!
//! `U = (V0 + V1) / 2 - sqrt((V0 - V1)^2 / 4 + D^2)` with the coupling `D`. The rate is the
//! instanton rate with the uniform correction of [`crate::uniform_rate`], because the action
//! of the orbit is only a little larger than `hbar` for the barrier of an electron transfer.
//!
//! At a vanishing coupling the barrier is a cusp and its orbit is that of the golden rule. The
//! rate of this orbit is right when it lies far below the cusp. Close to it a strong friction
//! makes it too large, up to three times, because particles cross the cusp again and again.
//! There a classical rate holds, from the best plane in all coordinates that divides reactant
//! and product. Both are joined with the weight `exp(-2 G)` of the classical one, where `G` is
//! the action of the path that rests on the cusp minus that of the orbit, in units of `hbar`.
//! The weight is an estimate: it was read from published rates of ring-polymer dynamics.
//!
//! The classical rate also says how much a coupling can speed up the reaction.

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use crate::diffusion::GapCurve;
use crate::cold::{cold_ln_kappa_with_options, ColdOptions, ColdSystem};
use crate::error::SiError;
use crate::linalg;
use crate::nonadiabatic_lobatto::LobattoGoldenOptions;
use crate::pes::{Pes, PesDeriv};
use crate::quad::gauss_legendre_rule;
use crate::soft_mode::ln_erfcx;
use crate::spectral::{log_two_sinh, PI};
use crate::uniform_rate::{CrossoverBar, CrossoverFamily, OwnOrbit};

/// Smallest barrier in units of `k_B T` for the orbits and the harmonic well. The rate over a
/// lower one is that of [`LowerSurface::over_a_low_barrier`].
const LEAST_BARRIER: f64 = 2.0;
/// Error of the logarithm of the rate over a low barrier that is always there, and the parts of
/// the corrections to the harmonic rate and to the classical one that are in it.
const LOW_BARRIER_ERROR: f64 = 0.2;
const CORRECTION_ERROR: f64 = 0.5;
/// Error of the logarithm of the same rate when the states are not harmonic enough to have a
/// barrier along the gap.
const NO_CURVE_ERROR: f64 = 0.7;
/// Gauss nodes for the transmission of a low barrier on each part of the energies, and the
/// largest energy above the top in units of `k_B T`.
const ENERGIES: usize = 24;
const HIGHEST_ENERGY: f64 = 40.0;
/// Largest `beta / beta_c` for which the parabolic barrier answers without any orbit. Tunnelling
/// adds at most 17 % there, and the orbits at `beta_c` are cold and slow to find.
const PARABOLIC: f64 = 0.3;
/// Coupling over `k_B T` below which no orbit is sought. The rate hardly differs from its limit
/// there, and the barrier is so narrow that the search takes minutes.
const WEAK: f64 = 0.5;
/// What the limit leaves open in `ln k`, for particles that tunnel far below the crossing, below
/// which the lower surface needs no orbit of its own. The cusp is then so sharp that the orbit
/// takes thousands of cosines, and the noise of its determinant is larger than all that it could
/// tell. In a double well at 0.03 both rates were 0.001 apart, and 16 other rows below this value
/// had no orbit. In a bath at 0.044 the two were further apart than the error of the estimate.
const SETTLED: f64 = 0.04;
/// The largest anharmonic correction of the barrier that enters the error. A larger one says
/// that the expansion does not converge, and not how large the error is.
const LARGEST_ANHARMONIC: f64 = 1.0;
/// Relative error of the rate of the orbit below a cusp, whose action is only a few `hbar`.
const ORBIT_ERROR: f64 = 0.3;
/// Error of the logarithm of the same rate at the top of the cusp when there is no classical one.
const CUSP_ERROR: f64 = 1.0;
/// Trial frequencies of the dividing plane and nodes of the integral over the gap.
const PLANES: usize = 120;
const GAPS: usize = 2001;
/// Newton steps to a stationary point, and halvings of one of them.
const STEPS: usize = 200;
const HALVINGS: usize = 12;
/// Distance of a stationary point from the exact one, as an energy over `k_B T`.
const AT_REST: f64 = 1e-14;
/// Steps of a search without progress that show the rounding in the states.
const WITHOUT_PROGRESS: usize = 8;
/// Largest rounding in which a search may end, over the thermal width of a coordinate or over
/// `k_B T`. The logarithm of a rate changes by about as much.
pub(crate) const LARGEST_ROUNDING: f64 = 1e-4;
/// Places that show the rounding in an energy, and the step between them.
const ROUNDING_PLACES: usize = 24;
const ROUNDING_STEP: f64 = 1e-7;
/// Displacement along a vibration for its third and fourth derivatives, over its width.
const DISPLACEMENT: f64 = 0.05;

/// Energy with its gradient and its Hessian, which is row-major.
#[derive(Clone)]
pub(crate) struct Local {
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<f64>,
}

/// The rounding in the states as a search meets it: what its steps leave once they no longer make
/// it smaller. The smooth states of a molecule are sums of large terms that cancel, so theirs
/// depends on the molecule and can be far above that of the numbers themselves.
#[derive(Default)]
pub(crate) struct Rounding {
    smallest: Option<f64>,
    /// What the steps since then have left.
    since: Vec<f64>,
}

impl Rounding {
    /// Whether the search has met it, and this point `left` no more than most of them.
    pub fn is_reached(&mut self, left: f64) -> bool {
        if self.smallest.is_none_or(|smallest| left < 0.5 * smallest) {
            self.smallest = Some(left);
            self.since.clear();
            return false;
        }
        self.since.push(left);
        if self.since.len() < WITHOUT_PROGRESS {
            return false;
        }
        let mut sorted = self.since.clone();
        sorted.sort_by(f64::total_cmp);
        let rounding = sorted[sorted.len() / 2];
        rounding <= LARGEST_ROUNDING && left <= rounding
    }
}

/// Rounding error of the energies of the states next to `x`: the scatter over a way so short that
/// they are parabolas on it. It is the larger one of the two states.
pub(crate) fn rounding_at<S: TwoStates>(states: &S, x: &[f64]) -> f64 {
    let of = |which: usize| {
        let energies: Vec<f64> = (0..ROUNDING_PLACES)
            .map(|k| {
                let place: Vec<f64> = x.iter().map(|x| x + k as f64 * ROUNDING_STEP).collect();
                states.state(which, &place).energy
            })
            .collect();
        let thirds = energies
            .windows(4)
            .map(|e| (e[3] - e[0]) - 3.0 * (e[2] - e[1]));
        let thirds: Vec<f64> = thirds.collect();
        // The square of a third difference has twenty times that of one energy.
        blue_norm2(&thirds) / (20.0 * thirds.len() as f64).sqrt()
    };
    of(0).max(of(1))
}

/// Two diabatic states with their coupling, in atomic units.
pub(crate) trait TwoStates {
    fn masses(&self) -> &[f64];

    /// The reactant for 0, the product for 1.
    fn state(&self, which: usize, x: &[f64]) -> Local;

    fn coupling(&self, x: &[f64]) -> Local;

    /// Accepted gradient of the action of a golden-rule path on these states, and the smaller one
    /// to which the search goes on while it can.
    fn path_tolerance(&self, _beta: f64) -> (f64, Option<f64>) {
        (LobattoGoldenOptions::default().newton_tolerance, None)
    }
}

/// These states with the product higher by `by`. Its lowest levels have the order of the real ones
/// then, and a cold path rests in the right well.
pub(crate) struct Raised<'a, S> {
    pub states: &'a S,
    pub by: f64,
}

impl<S: TwoStates> TwoStates for Raised<'_, S> {
    fn masses(&self) -> &[f64] {
        self.states.masses()
    }

    fn state(&self, which: usize, x: &[f64]) -> Local {
        let mut local = self.states.state(which, x);
        if which == 1 {
            local.energy += self.by;
        }
        local
    }

    fn coupling(&self, x: &[f64]) -> Local {
        self.states.coupling(x)
    }

    fn path_tolerance(&self, beta: f64) -> (f64, Option<f64>) {
        self.states.path_tolerance(beta)
    }
}

/// The lower surface with the coupling multiplied by `factor`.
pub(crate) struct LowerSurface<'a, S> {
    pub states: &'a S,
    pub factor: f64,
}

impl<S: TwoStates> LowerSurface<'_, S> {
    fn local(&self, x: &[f64]) -> Local {
        let d = x.len();
        let [a, b] = [0, 1].map(|which| self.states.state(which, x));
        let coupling = self.states.coupling(x);
        let half = 0.5 * (a.energy - b.energy);
        let value = self.factor * coupling.energy;
        let size = half.hypot(value);
        let (sine, cosine) = (half / size, value / size);
        // The lower state minus the shift, which loses no digits far from the crossing.
        let energy = a.energy.min(b.energy) - value * value / (half.abs() + size);
        // Shares of the two states and of the coupling in the lower one.
        let shares = [
            0.5 * (1.0 - sine),
            0.5 * (1.0 + sine),
            -cosine * self.factor,
        ];
        let mix = |of: fn(&Local) -> &Vec<f64>, k: usize| {
            exact_dot_f64(&shares, &[of(&a)[k], of(&b)[k], of(&coupling)[k]])
        };
        let turn: Vec<f64> = (0..d)
            .map(|k| {
                0.5 * cosine * (a.gradient[k] - b.gradient[k])
                    - sine * self.factor * coupling.gradient[k]
            })
            .collect();
        Local {
            energy,
            gradient: (0..d).map(|k| mix(|local| &local.gradient, k)).collect(),
            hessian: (0..d * d)
                .map(|k| mix(|local| &local.hessian, k) - turn[k / d] * turn[k % d] / size)
                .collect(),
        }
    }
}

impl<S: TwoStates> Pes for LowerSurface<'_, S> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        debug_assert_eq!(xs.len(), n_geom * n_dof);
        let points: Vec<Local> = xs.chunks_exact(n_dof).map(|x| self.local(x)).collect();
        let all = |of: fn(&Local) -> &Vec<f64>| points.iter().flat_map(of).copied().collect();
        PesDeriv {
            energy: points.iter().map(|point| point.energy).collect(),
            gradient: (deriv >= 1).then(|| all(|point| &point.gradient)),
            hessian: (deriv >= 2).then(|| all(|point| &point.hessian)),
        }
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn whole_hessian(&mut self, x: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        Ok(Some(self.local(x).hessian))
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let hessian = self.local(x).hessian;
        Ok(hessian
            .chunks_exact(x.len())
            .map(|row| exact_dot_f64(row, v))
            .collect())
    }

    fn products(
        &mut self,
        points: &[f64],
        directions: &[f64],
        n_points: usize,
        n_dof: usize,
        n_directions: usize,
    ) -> Result<Vec<f64>, SiError> {
        let cells = n_points * n_dof;
        if points.len() != cells || directions.len() != n_directions * cells {
            return Err(SiError::value(
                "the points and the directions have different sizes",
            ));
        }
        let hessians: Vec<Vec<f64>> = points
            .chunks_exact(n_dof)
            .map(|x| self.local(x).hessian)
            .collect();
        let products: Vec<f64> = directions
            .chunks_exact(n_dof)
            .enumerate()
            .flat_map(|(k, v)| {
                let rows = hessians[k % n_points].chunks_exact(n_dof);
                rows.map(move |row| exact_dot_f64(row, v))
            })
            .collect();
        if products.iter().all(|value| value.is_finite()) {
            Ok(products)
        } else {
            Err(SiError::runtime(
                "the lower surface has a Hessian that is not finite",
            ))
        }
    }
}

/// A stationary point with its vibrations.
struct Rest {
    x: Vec<f64>,
    energy: f64,
    /// Mass-weighted curvatures from the lowest one on.
    curvatures: Vec<f64>,
    /// `ln` of the harmonic partition function over the stable vibrations is minus this.
    log_2sinh: f64,
    /// First anharmonic correction of the logarithm of the partition function.
    anharmonic: f64,
}

/// Classical rates on the lower surface, see [`LowerSurface::classical`].
struct Classical<const N: usize> {
    ln_rates: [f64; N],
    /// Mean square of the gap of the states.
    variance: f64,
    /// Slope of the mean of the states along the gap.
    tilt: f64,
}

/// The reactant of a lower surface as a state of its own.
pub(crate) struct Well {
    rest: Rest,
    /// `ln` of its partition function over that without the coupling.
    deeper: f64,
    /// Barrier over `k_B T`.
    barrier: f64,
}

/// What the rate on the lower surface is made of.
#[derive(Clone, Debug)]
pub(crate) struct LowerRate {
    /// `ln k` in atomic units, with the reactant of the lower surface.
    pub ln_rate: f64,
    /// Estimated error of `ln_rate`.
    pub error: f64,
    /// The part of the anharmonicity of the reactant, which the joined rate has too.
    pub reactant: f64,
    pub method: Method,
    /// `ln k` at a vanishing coupling and its estimated error.
    pub limit: f64,
    pub limit_error: f64,
    /// Whether `ln_rate` is the limit and a change from it, so that it moves with the limit.
    pub follows_limit: bool,
    /// By how much the coupling raises `ln k` of the particles that cross by heat, times their
    /// share.
    pub thermal_rise: f64,
    /// `beta / beta_c`.
    pub crossover_ratio: f64,
    /// Barrier over `k_B T`, without zero-point energies.
    pub barrier: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Method {
    /// The uniform formula.
    Uniform,
    /// One orbit, with the half of the integral over its unstable mode that it has.
    Orbit,
    /// The integral over the unstable mode of the barrier, with its quartic part from
    /// [`PARABOLIC`] on.
    SoftMode,
    /// The limit at a vanishing coupling and the change from it, to first order for the orbit
    /// and that of the classical rate.
    Limit,
    /// The rate over a barrier below [`LEAST_BARRIER`] times `k_B T`.
    LowBarrier,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform-instanton",
            Self::Orbit => "instanton",
            Self::SoftMode => "barrier-top",
            Self::Limit => "from-limit",
            Self::LowBarrier => "low-barrier",
        }
    }
}

impl LowerRate {
    /// The part of the growth of `ln k` with the coupling that comes from particles that cross
    /// by heat.
    pub fn thermal_growth(&self) -> f64 {
        self.thermal_rise.min(self.ln_rate - self.limit).max(0.0)
    }

    /// This rate as it joins the golden rule, where the lower surface has the `weight`.
    ///
    /// Over a low barrier `ln_rate` has the harmonic formula for the curve along the gap. The top
    /// of that curve gets sharper with a smaller coupling, so the formula has no limit, and
    /// `ln_rate` can fall below its own limit. Such a fall is no change with the coupling, and
    /// the share of the golden rule does not have it.
    pub fn with_weight(self, weight: f64) -> Self {
        let change = self.ln_rate - self.limit;
        if self.method != Method::LowBarrier || change >= 0.0 {
            return self;
        }
        Self {
            ln_rate: self.limit + weight * change,
            ..self
        }
    }
}

impl LowerRate {
    /// The rate over a low barrier from this one, whose `ln_rate` is that of a classical particle
    /// with a harmonic well and top.
    ///
    /// A particle tunnels through a parabola, but not with less energy than the well has. The
    /// harmonic well and top are then replaced by the whole curve along the gap, see
    /// [`crate::diffusion`]. The rate at a vanishing coupling is that of the same curve with a
    /// cusp, or that of the golden-rule orbit where this is larger.
    fn over_a_low_barrier(self, curve: Option<GapCurve>, anharmonic: f64) -> Result<Self, SiError> {
        let ln_kappa = low_ln_kappa(self.crossover_ratio, self.barrier)?;
        let ln = |curve: &GapCurve| {
            let harmonic = curve.harmonic_rate()?;
            let rate = curve.rate();
            let without = GapCurve {
                coupling: 0.0,
                ..*curve
            };
            Some((
                ln_certified(rate / harmonic),
                ln_certified(rate / without.rate()),
            ))
        };
        let (ln_curve, rise, missing) = match curve.as_ref().and_then(ln) {
            Some((whole, rise)) => (whole, rise, 0.0),
            None => (0.0, self.thermal_rise, NO_CURVE_ERROR),
        };
        let ln_rate = self.ln_rate + ln_kappa + ln_curve;
        let parts = [
            self.error,
            CORRECTION_ERROR * ln_kappa,
            CORRECTION_ERROR * ln_curve,
            missing,
            CORRECTION_ERROR * anharmonic,
        ];
        let found = Self {
            ln_rate,
            error: blue_norm2(&parts),
            limit: self.limit.max(ln_rate - rise),
            thermal_rise: rise.max(0.0),
            ..self
        };
        if found.ln_rate.is_finite() && found.limit.is_finite() && found.error.is_finite() {
            Ok(found)
        } else {
            Err(SiError::runtime(
                "the rate over the low barrier is not finite",
            ))
        }
    }
}

/// Times from the hop and coordinates of a path on one state.
pub(crate) type Side = Vec<(f64, Vec<f64>)>;

/// The golden-rule orbit as an orbit on the lower surface at a vanishing coupling.
#[derive(Clone, Debug)]
pub(crate) struct CuspOrbit {
    /// `ln k` on the lower surface.
    pub ln_rate: f64,
    /// `S / hbar` from the minimum of the reactant.
    pub action: f64,
    /// Times from the hop and coordinates on either state.
    pub sides: [Side; 2],
}

pub(crate) fn weighted(local: &Local, masses: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let d = masses.len();
    let gradient = local.gradient.iter().zip(masses);
    let hessian = local.hessian.iter().enumerate();
    (
        gradient.map(|(g, mass)| g / mass.sqrt()).collect(),
        hessian
            .map(|(k, h)| h / (masses[k / d] * masses[k % d]).sqrt())
            .collect(),
    )
}

/// Column `k` of the row-major matrix.
fn column(matrix: &[f64], d: usize, k: usize) -> Vec<f64> {
    matrix.iter().skip(k).step_by(d).copied().collect()
}

/// The harmonic mean square of a vibration in mass-weighted coordinates.
pub(crate) fn width_squared(curvature: f64, beta: f64) -> f64 {
    let frequency = curvature.sqrt();
    0.5 / (frequency * (0.5 * beta * frequency).tanh())
}

fn sum_of_exps(exponents: &[f64], largest: f64) -> f64 {
    let parts = exponents.iter().map(|value| (value - largest).exp());
    exact_sum_f64(&parts.collect::<Vec<_>>())
}

/// Minus `ln` of the partition function of harmonic vibrations.
pub(crate) fn log_of_sinhs(frequencies: &[f64], beta: f64) -> Result<f64, SiError> {
    let parts = frequencies.iter().map(|w| log_two_sinh(0.5 * beta * w));
    Ok(exact_sum_f64(&parts.collect::<Result<Vec<_>, _>>()?))
}

impl<S: TwoStates> LowerSurface<'_, S> {
    /// The minimum for `unstable = 0` and the saddle for `unstable = 1` next to `start`.
    fn rest(&self, start: &[f64], unstable: usize, beta: f64) -> Result<Rest, SiError> {
        let masses = self.states.masses();
        let d = masses.len();
        let what = if unstable == 0 { "reactant" } else { "saddle" };
        let missing = |why: &str| {
            Err(SiError::value(format!(
                "the lower adiabatic surface has no {what}: {why}"
            )))
        };
        let mut x = start.to_vec();
        let mut local = self.local(&x);
        let mut rounding = Rounding::default();
        for _ in 0..STEPS {
            let (gradient, hessian) = weighted(&local, masses);
            if !gradient.iter().chain(&hessian).all(|v| v.is_finite()) {
                return missing("a derivative is not finite");
            }
            let (curvatures, modes) = linalg::eigh(&hessian, d)?;
            let mut step = vec![0.0; d];
            let mut distance = 0.0;
            for (k, curvature) in curvatures.iter().enumerate() {
                let mode = column(&modes, d, k);
                let force = -exact_dot_f64(&mode, &gradient);
                let up = if k < unstable { -1.0 } else { 1.0 };
                let length = up * force / curvature.abs();
                distance += (force * length).abs();
                step.iter_mut()
                    .zip(&mode)
                    .for_each(|(s, m)| *s += length * m);
            }
            let left = distance * beta;
            if left <= AT_REST || rounding.is_reached(left.sqrt()) {
                let below = curvatures.iter().filter(|c| **c <= 0.0).count();
                if below != unstable {
                    return missing("the search ended at a point of another kind");
                }
                let stable: Vec<f64> = curvatures[unstable..].iter().map(|c| c.sqrt()).collect();
                let log_2sinh = log_of_sinhs(&stable, beta)?;
                let anharmonic = self.anharmonic(&x, &curvatures, &modes, unstable, beta)?;
                return Ok(Rest {
                    x,
                    energy: local.energy,
                    curvatures,
                    log_2sinh,
                    anharmonic,
                });
            }
            let size = |local: &Local| {
                let (gradient, _) = weighted(local, masses);
                blue_norm2(&gradient)
            };
            let before = size(&local);
            for halving in 0..=HALVINGS {
                let share = 0.5f64.powi(halving as i32);
                let moved: Vec<f64> = (0..d)
                    .map(|k| x[k] + share * step[k] / masses[k].sqrt())
                    .collect();
                let there = self.local(&moved);
                // A smaller gradient alone would let a step leave the top of the cusp.
                if size(&there) <= (1.0 - 0.5 * share) * before || halving == HALVINGS {
                    (x, local) = (moved, there);
                    break;
                }
            }
        }
        missing("the search did not settle")
    }

    /// The saddle next to `start`.
    pub fn saddle(&self, start: &[f64], beta: f64) -> Option<Vec<f64>> {
        self.rest(start, 1, beta).ok().map(|saddle| saddle.x)
    }

    /// First correction of `ln Q` beyond the harmonic vibrations, from the third and fourth
    /// derivatives of the surface. The cubic part is that of classical vibrations with the
    /// widths of the quantum ones.
    fn anharmonic(
        &self,
        x: &[f64],
        curvatures: &[f64],
        modes: &[f64],
        skipped: usize,
        beta: f64,
    ) -> Result<f64, SiError> {
        let masses = self.states.masses();
        let d = masses.len();
        let kept = skipped..d;
        let columns: Vec<Vec<f64>> = (0..d).map(|k| column(modes, d, k)).collect();
        let square: Vec<f64> = curvatures
            .iter()
            .map(|curvature| width_squared(curvature.abs(), beta))
            .collect();
        // Entries of the Hessian between the kept modes, at a point along the mode `k`.
        let along = |k: usize, shift: f64| -> Vec<Vec<f64>> {
            let point: Vec<f64> = (0..d)
                .map(|i| x[i] + shift * columns[k][i] / masses[i].sqrt())
                .collect();
            let (_, hessian) = weighted(&self.local(&point), masses);
            let images: Vec<Vec<f64>> = kept
                .clone()
                .map(|i| {
                    hessian
                        .chunks_exact(d)
                        .map(|row| exact_dot_f64(row, &columns[i]))
                        .collect()
                })
                .collect();
            kept.clone()
                .map(|i| {
                    let row = images.iter().map(|image| exact_dot_f64(image, &columns[i]));
                    row.collect()
                })
                .collect()
        };
        let rest = along(0, 0.0);
        let (mut quartic, mut cubic) = (Vec::new(), Vec::new());
        for k in kept.clone() {
            let shift = DISPLACEMENT * square[k].sqrt();
            let (up, down) = (along(k, shift), along(k, -shift));
            let own: Vec<f64> = kept.clone().map(|i| square[i]).collect();
            let mut trace = Vec::new();
            for i in 0..own.len() {
                let bend = (up[i][i] - rest[i][i]) + (down[i][i] - rest[i][i]);
                quartic.push(bend / (shift * shift) * own[i] * square[k]);
                trace.push((up[i][i] - down[i][i]) / (2.0 * shift) * own[i]);
                for j in 0..own.len() {
                    let third = (up[i][j] - down[i][j]) / (2.0 * shift);
                    cubic.push(third * third * own[i] * own[j] * square[k] / 12.0);
                }
            }
            cubic.push(square[k] * exact_sum_f64(&trace).powi(2) / 8.0);
        }
        Ok(beta * (exact_sum_f64(&cubic) - exact_sum_f64(&quartic) / 8.0))
    }

    /// By how much the coupling lowers the action of the golden-rule orbit, in units of `hbar`.
    /// The orbit stays where it is, which is right to first order. The gap of the states is
    /// linear in time between the nodes.
    fn lowering(&self, cusp: &CuspOrbit) -> f64 {
        // Antiderivative of `sqrt(h^2 + D^2) - h` in the half gap `h`.
        let integral = |half: f64, coupling: f64| {
            let square = coupling * coupling;
            0.5 * square * (half / (half.hypot(coupling) + half) + (half / coupling).asinh())
        };
        let mut parts = Vec::new();
        for side in &cusp.sides {
            let (mut time, mut half) = (0.0, 0.0);
            for (next, x) in side {
                let [a, b] = [0, 1].map(|which| self.states.state(which, x).energy);
                let coupling = self.factor * self.states.coupling(x).energy.abs();
                let there = 0.5 * (b - a).abs();
                let step = (next - time).abs();
                if coupling > 0.0 {
                    let change = there - half;
                    parts.push(if change.abs() > 1e-6 * there {
                        step * (integral(there, coupling) - integral(half, coupling)) / change
                    } else {
                        step * coupling * coupling / (there.hypot(coupling) + there)
                    });
                }
                (time, half) = (*next, there);
            }
        }
        // Each side runs from the hop to the turning point, and the orbit goes there and back.
        2.0 * exact_sum_f64(&parts)
    }

    /// `ln k` of classical particles on this surface with the coupling `values` at the
    /// crossing, each with the best plane through it. The states are harmonic about it and the
    /// coupling is constant. The vibrations keep their quantum partition functions. `None` when
    /// the mean of the states has no minimum.
    fn classical<const N: usize>(
        &self,
        crossing: &[f64],
        frequencies: &[f64],
        beta: f64,
        values: [f64; N],
    ) -> Result<Option<Classical<N>>, SiError> {
        let masses = self.states.masses();
        let d = masses.len();
        let states = [0, 1].map(|which| self.states.state(which, crossing));
        let height = 0.5 * (states[0].energy + states[1].energy);
        let [a, b] = states.each_ref().map(|state| weighted(state, masses));
        let half = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter().zip(b).map(|(a, b)| 0.5 * (a + b)).collect()
        };
        let (curvatures, modes) = linalg::eigh(&half(&a.1, &b.1), d)?;
        if !(curvatures[0] > 0.0) {
            return Ok(None);
        }
        let gap: Vec<f64> = b.0.iter().zip(&a.0).map(|(b, a)| b - a).collect();
        let mean = half(&a.0, &b.0);
        // Slope of the mean of the states along the gap.
        let tilt = exact_dot_f64(&mean, &gap) / exact_dot_f64(&gap, &gap);
        let slopes: Vec<f64> = (0..d)
            .map(|k| exact_dot_f64(&column(&modes, d, k), &gap))
            .collect();
        let roots: Vec<f64> = curvatures
            .iter()
            .map(|curvature| curvature.sqrt())
            .collect();
        let vibrations = log_of_sinhs(frequencies, beta)? - log_of_sinhs(&roots, beta)?;
        let constant =
            vibrations - beta * height - ln_certified(2.0 * PI) - 0.5 * ln_certified(beta);
        let sum = |of: &dyn Fn(usize) -> f64| exact_sum_f64(&(0..d).map(of).collect::<Vec<_>>());
        let free = sum(&|k| slopes[k] * slopes[k] / (beta * curvatures[k]));
        let mut best = [f64::INFINITY; N];
        let (slowest, fastest) = (roots[0] / 3.0, 3.0 * roots[d - 1]);
        for plane in 0..PLANES {
            let place = plane as f64 / (PLANES - 1) as f64;
            let square = (slowest * (fastest / slowest).powf(place)).powi(2);
            let normal: Vec<f64> = (0..d)
                .map(|k| slopes[k] / (curvatures[k] + square))
                .collect();
            let own = sum(&|k| normal[k] * normal[k] / (beta * curvatures[k]));
            let both = sum(&|k| normal[k] * slopes[k] / (beta * curvatures[k]));
            let flux = 0.5 * ln_certified(exact_dot_f64(&normal, &normal) / own);
            // Mean square of the gap within the plane.
            let within = (free - both * both / own).max(0.0);
            if within <= 1e-12 * free {
                for (best, coupling) in best.iter_mut().zip(values) {
                    *best = best.min(constant + flux + beta * coupling);
                }
                continue;
            }
            let reach = 9.0 * within.sqrt() + beta * within * (0.5 + tilt.abs());
            let step = 2.0 * reach / (GAPS - 1) as f64;
            for (best, coupling) in best.iter_mut().zip(values) {
                let exponent = |k: usize| {
                    let gap = k as f64 * step - reach;
                    beta * ((0.5 * gap).hypot(coupling) - tilt * gap) - 0.5 * gap * gap / within
                };
                let exponents: Vec<f64> = (0..GAPS).map(exponent).collect();
                let largest = exponents.iter().copied().fold(f64::MIN, f64::max);
                let total = sum_of_exps(&exponents, largest);
                let average =
                    largest + ln_certified(total * step) - 0.5 * ln_certified(2.0 * PI * within);
                *best = best.min(constant + flux + average);
            }
        }
        let found = best.iter().all(|value| value.is_finite());
        Ok(found.then_some(Classical {
            ln_rates: best,
            variance: free,
            tilt,
        }))
    }

    /// The minimum on the side of the reactant, and `ln` of its partition function over that
    /// without the coupling.
    fn reactant(
        &self,
        minimum: &[f64],
        frequencies: &[f64],
        beta: f64,
    ) -> Result<(Rest, f64), SiError> {
        let reactant = self.rest(minimum, 0, beta)?;
        let [own, other] = [0, 1].map(|which| self.states.state(which, &reactant.x).energy);
        if !(own < other) {
            return Err(SiError::value(
                "the coupling leaves no minimum of the lower adiabatic surface on the side of the \
                 reactant, so there is no rate constant. A smaller coupling has one",
            ));
        }
        let deeper = log_of_sinhs(frequencies, beta)? - reactant.log_2sinh - beta * reactant.energy;
        Ok((reactant, deeper))
    }

    /// `ln` of the partition function of the reactant on this surface over that without the
    /// coupling.
    pub fn deeper(&self, minimum: &[f64], frequencies: &[f64], beta: f64) -> Result<f64, SiError> {
        Ok(self.reactant(minimum, frequencies, beta)?.1)
    }

    /// The reactant. `minimum` and `crossing` are those of the diabatic states, and `frequencies`
    /// those of their reactant, whose minimum has the energy zero.
    pub fn well(
        &self,
        minimum: &[f64],
        crossing: &[f64],
        frequencies: &[f64],
        beta: f64,
    ) -> Result<Well, SiError> {
        let (rest, deeper) = self.reactant(minimum, frequencies, beta)?;
        let saddle = self.rest(crossing, 1, beta)?;
        let barrier = beta * (saddle.energy - rest.energy);
        if !(barrier > 0.0) {
            return Err(SiError::value(
                "the lower adiabatic surface has no barrier between the reactant and the product, \
                 so there is no rate constant. A smaller coupling has one",
            ));
        }
        Ok(Well {
            rest,
            deeper,
            barrier,
        })
    }

    /// The rate on this surface from `well`, which can be that of the states without
    /// [`Raised`]. `crossing` is that of the diabatic states of this surface.
    pub fn rate(
        &mut self,
        well: &Well,
        crossing: &[f64],
        frequencies: &[f64],
        beta: f64,
        cusp: &CuspOrbit,
    ) -> Result<LowerRate, SiError> {
        let Well {
            rest: reactant,
            deeper,
            ..
        } = well;
        let saddle = self.rest(crossing, 1, beta)?;
        let barrier = beta * (saddle.energy - reactant.energy);
        let crossover = 2.0 * PI / (-saddle.curvatures[0]).sqrt();
        let ratio = beta / crossover;
        let transition =
            reactant.log_2sinh - saddle.log_2sinh - barrier - ln_certified(2.0 * PI * beta);

        let coupling = self.factor * self.states.coupling(crossing).energy.abs();
        let height = self.states.state(0, crossing).energy;
        let weight = exp_certified(-2.0 * (beta * height - cusp.action).max(0.0));
        let classical = self.classical(crossing, frequencies, beta, [0.0, coupling])?;
        let (limit, limit_error, rise) = match &classical {
            Some(Classical {
                ln_rates: [without, with],
                ..
            }) => {
                let excess = weight * (cusp.ln_rate - without).max(0.0);
                let rise = (with - without).min(beta * coupling);
                (cusp.ln_rate - excess, ORBIT_ERROR.hypot(0.5 * excess), rise)
            }
            None => (
                cusp.ln_rate,
                ORBIT_ERROR.hypot(CUSP_ERROR * weight),
                beta * coupling,
            ),
        };
        if well.barrier < LEAST_BARRIER {
            let curve = classical.map(|found| GapCurve {
                reorganization: 0.5 * beta * beta * found.variance,
                driving: beta * beta * found.variance * found.tilt,
                coupling: beta * coupling,
            });
            let anharmonic = saddle.anharmonic.abs().min(LARGEST_ANHARMONIC);
            let found = LowerRate {
                ln_rate: transition,
                error: LOW_BARRIER_ERROR,
                reactant: reactant.anharmonic.abs().min(LARGEST_ANHARMONIC),
                method: Method::LowBarrier,
                limit,
                limit_error,
                follows_limit: false,
                thermal_rise: rise,
                crossover_ratio: ratio,
                barrier: well.barrier,
            };
            return found.over_a_low_barrier(curve, anharmonic);
        }
        let highest = limit + rise - deeper;
        let lowest = (limit - deeper.max(0.0)).min(highest);
        let width = highest - lowest;
        let system = ColdSystem {
            masses: self.states.masses(),
            x_ts: &saddle.x,
            e_ts: saddle.energy,
            molecule: false,
            periodic: false,
        };
        // The classical particles feel the whole change of the barrier, and those that tunnel
        // far below the crossing only that along their path.
        // The change of the fluctuations about the path is left out.
        let lowered = (limit + self.lowering(cusp) - deeper).clamp(lowest, highest);
        let spread = ((highest - lowered) * (weight * (1.0 - weight)).sqrt())
            .hypot(0.5 * (1.0 - weight) * (lowered - lowest));
        let mut found = LowerRate {
            ln_rate: lowered + weight * (highest - lowered),
            error: spread,
            reactant: reactant.anharmonic.abs(),
            method: Method::Limit,
            limit,
            limit_error,
            follows_limit: true,
            thermal_rise: weight * rise,
            crossover_ratio: ratio,
            barrier: well.barrier,
        };
        let settled = weight < 0.5 && spread < SETTLED;
        let transmission = if beta * coupling < WEAK || settled {
            None
        } else {
            self.transmission(&system, beta, crossover)
        };
        if let Some((ln_kappa, order, method)) = transmission {
            let value = transition + ln_kappa;
            if value < highest {
                found.follows_limit = value < lowest;
                let value = value.max(lowest);
                let anharmonic = saddle.anharmonic.abs().min(LARGEST_ANHARMONIC);
                let farthest = (value - lowest).max(highest - value);
                found.ln_rate = value;
                found.error = order.hypot(anharmonic).min(farthest);
                found.method = method;
            } else {
                found.ln_rate = highest;
                found.error = spread
                    .max((1.0 - weight) * width)
                    .min(order.hypot(value - highest));
            }
        }
        if found.ln_rate.is_finite() && found.error.is_finite() {
            Ok(found)
        } else {
            Err(SiError::runtime(
                "the rate on the lower adiabatic surface is not finite",
            ))
        }
    }

    /// `ln kappa`, its error without the anharmonicity of the barrier, and where it is from.
    fn transmission(
        &mut self,
        system: &ColdSystem<'_>,
        beta: f64,
        crossover: f64,
    ) -> Option<(f64, f64, Method)> {
        let ratio = beta / crossover;
        if ratio > CrossoverFamily::OWN_ORBIT_FROM {
            let rate = cold_ln_kappa_with_options(self, system, beta, ColdOptions::default());
            let rate = rate.ok()?;
            let gap = -rate.action;
            if !(gap > 0.0) {
                return None;
            }
            let uniform = OwnOrbit::new(self, system, beta, crossover, &rate)
                .and_then(|orbit| orbit.uniform());
            if let Ok(uniform) = uniform {
                let order = 0.5 * (uniform.ln_kappa - rate.log_kappa).abs();
                let error = order.hypot(open_in(&uniform.bar)).hypot(rate.bar);
                return Some((uniform.ln_kappa, error, Method::Uniform));
            }
            // erfc(-x) / 2 with x^2 the action.
            let half = ln_erfcx(-gap.sqrt()).ok()? - gap - ln_certified(2.0);
            let error = (0.5 * half).hypot(rate.bar);
            return Some((rate.log_kappa + half, error, Method::Orbit));
        }
        let parabolic = (ratio < 1.0).then(|| parabolic_ln_kappa(ratio));
        if let Some(ln_kappa) = parabolic.filter(|_| ratio < PARABOLIC) {
            return Some((ln_kappa, 0.5 * ln_kappa, Method::SoftMode));
        }
        let family = CrossoverFamily::new(self, system, crossover, ColdOptions::default).ok()?;
        let soft = family.soft_mode(beta).ok()?;
        // The second one holds where a mode across the path stiffens so much that the first
        // one is refused.
        match family.uniform(beta).or_else(|_| family.bounded(beta)) {
            Ok(uniform) => {
                let order = 0.5 * (uniform.ln_kappa - soft).abs();
                let bar = uniform.bar;
                let error = order.hypot(open_in(&bar)).hypot(bar.numerical);
                Some((uniform.ln_kappa, error, Method::Uniform))
            }
            Err(_) => {
                // Below the crossover nothing is left that shows how wrong `soft` is.
                let plain = parabolic?;
                Some((soft, 0.5 * (soft - plain).abs(), Method::SoftMode))
            }
        }
    }
}

/// What the orbits leave open in a uniform rate. The rest of its bar is about the barrier along
/// the path, and the distance to the other formula stands for it here.
fn open_in(bar: &CrossoverBar) -> f64 {
    bar.continuation.hypot(bar.zero_point_push)
}

/// `ln` of the transmission of a parabolic barrier for particles whose energy is at least that of
/// the well, `barrier` times `k_B T` below the top. It has a value at every `beta / beta_c`.
fn low_ln_kappa(ratio: f64, barrier: f64) -> Result<f64, SiError> {
    let rule = gauss_legendre_rule(ENERGIES)?;
    // Energies in `k_B T`. The probability goes from zero to one over about `ratio`.
    let mut ends = vec![0.0];
    let mut end = 0.5 * ratio;
    while end < HIGHEST_ENERGY {
        ends.push(end);
        end = (2.0 * end).min(end + 2.0);
    }
    ends.push(HIGHEST_ENERGY);
    let mut terms = Vec::new();
    for pair in ends.windows(2) {
        let (centre, half) = (0.5 * (pair[0] + pair[1]), 0.5 * (pair[1] - pair[0]));
        for (x, w) in rule.nodes.iter().zip(&rule.weights) {
            let energy = centre + half * x;
            let probability = 1.0 / (1.0 + exp_certified(-energy / ratio));
            terms.push(half * w * exp_certified(-energy) * probability);
        }
        let (near, far) = (pair[0].min(barrier), pair[1].min(barrier));
        let (centre, half) = (0.5 * (near + far), 0.5 * (far - near));
        for (x, w) in rule.nodes.iter().zip(&rule.weights) {
            let depth = centre + half * x;
            let probability = 1.0 / (1.0 + exp_certified(depth / ratio));
            terms.push(half * w * exp_certified(depth) * probability);
        }
    }
    Ok(ln_certified(exact_sum_f64(&terms)))
}

/// `ln` of the transmission of a parabolic barrier.
fn parabolic_ln_kappa(ratio: f64) -> f64 {
    ln_certified(PI * ratio / (PI * ratio).sin())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two wells in two coordinates with different masses, and a coupling that depends on the
    /// second one.
    struct Wells;

    impl TwoStates for Wells {
        fn masses(&self) -> &[f64] {
            &[1.0, 2.0]
        }

        fn state(&self, which: usize, x: &[f64]) -> Local {
            let side = if which == 0 { 3.0 } else { -3.0 };
            let [a, b] = [x[0] + side, x[1] + 0.1 * side];
            Local {
                energy: 0.5 * a * a + b * b + 0.05 * b.powi(4) - which as f64,
                gradient: vec![a, 2.0 * b + 0.2 * b.powi(3)],
                hessian: vec![1.0, 0.0, 0.0, 2.0 + 0.6 * b * b],
            }
        }

        fn coupling(&self, x: &[f64]) -> Local {
            Local {
                energy: 1.0 + 0.2 * x[1],
                gradient: vec![0.0, 0.2],
                hessian: vec![0.0; 4],
            }
        }
    }

    #[test]
    fn a_search_ends_at_the_rounding_and_not_before() {
        let ends_at = |left: &dyn Fn(usize) -> f64| {
            let mut rounding = Rounding::default();
            (0..STEPS).find(|step| rounding.is_reached(left(*step)))
        };
        // A slow search still halves what is left now and then.
        assert_eq!(ends_at(&|step| 0.9_f64.powi(step as i32)), None);
        // Four quadratic steps, and then rounding between 1 and 3 times its size.
        let rounded = |size: f64| {
            move |step: usize| match step {
                0..4 => 0.1_f64.powi(1 << step).max(size),
                _ => size * (1 + step % 3) as f64,
            }
        };
        for size in [1e-12, 1e-7, 3e-5] {
            let step = ends_at(&rounded(size)).unwrap();
            assert!(step < 20 && rounded(size)(step) <= 2.0 * size, "{size}");
        }
        assert_eq!(ends_at(&rounded(1e-3)), None);
    }

    #[test]
    fn the_derivatives_are_those_of_the_lower_eigenvalue() {
        let surface = LowerSurface {
            states: &Wells,
            factor: 0.7,
        };
        for x in [[0.1, -0.2], [-2.9, 0.4], [1.3, 0.8]] {
            let here = surface.local(&x);
            let [a, b] = [0, 1].map(|k| Wells.state(k, &x).energy);
            let coupling = 0.7 * Wells.coupling(&x).energy;
            let expected = 0.5 * (a + b) - (0.25 * (a - b).powi(2) + coupling * coupling).sqrt();
            assert!((here.energy - expected).abs() < 1e-13);
            for k in 0..2 {
                let step = 1e-5;
                let moved = |shift: f64| {
                    let mut point = x;
                    point[k] += shift;
                    surface.local(&point)
                };
                let (up, down) = (moved(step), moved(-step));
                let slope = (up.energy - down.energy) / (2.0 * step);
                assert!((slope - here.gradient[k]).abs() < 1e-8);
                for i in 0..2 {
                    let bend = (up.gradient[i] - down.gradient[i]) / (2.0 * step);
                    assert!((bend - here.hessian[2 * i + k]).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn the_searches_end_at_a_minimum_and_a_saddle() {
        let surface = LowerSurface {
            states: &Wells,
            factor: 0.7,
        };
        let reactant = surface.rest(&[-3.0, -0.3], 0, 2.0).unwrap();
        let saddle = surface.rest(&[0.1, 0.0], 1, 2.0).unwrap();
        for rest in [&reactant, &saddle] {
            let slope = surface.local(&rest.x).gradient;
            assert!(slope.iter().all(|g| g.abs() < 1e-7), "{slope:?}");
        }
        assert!(reactant.curvatures[0] > 0.0);
        assert!(saddle.curvatures[0] < 0.0 && saddle.curvatures[1] > 0.0);
        assert!(saddle.energy > reactant.energy + 2.0);
    }

    /// `ln Z` of `x^2/2 + 0.02 x^4` in one coordinate, from its classical limit: the first
    /// correction is `-3 * 0.02 / beta` at high temperature.
    #[test]
    fn the_anharmonic_correction_is_that_of_a_quartic_well() {
        struct Quartic;
        impl TwoStates for Quartic {
            fn masses(&self) -> &[f64] {
                &[1.0]
            }
            fn state(&self, which: usize, x: &[f64]) -> Local {
                let x = x[0];
                Local {
                    energy: 0.5 * x * x + 0.02 * x.powi(4) + 1e6 * which as f64,
                    gradient: vec![x + 0.08 * x.powi(3)],
                    hessian: vec![1.0 + 0.24 * x * x],
                }
            }
            fn coupling(&self, _: &[f64]) -> Local {
                Local {
                    energy: 1e-3,
                    gradient: vec![0.0],
                    hessian: vec![0.0],
                }
            }
        }
        let surface = LowerSurface {
            states: &Quartic,
            factor: 1.0,
        };
        let beta = 0.05;
        let rest = surface.rest(&[0.3], 0, beta).unwrap();
        let expected = -3.0 * 0.02 / beta;
        assert!((rest.anharmonic / expected - 1.0).abs() < 1e-3);
    }

    /// Well above the crossover and for a high barrier it is the factor of a parabola. A thin and
    /// low barrier lets half of all particles pass, from the energy of the well on.
    #[test]
    fn the_transmission_over_a_low_barrier_has_its_limits() {
        for ratio in [0.1, 0.5] {
            let expected = (PI * ratio / (PI * ratio).sin()).ln();
            let found = low_ln_kappa(ratio, 60.0).unwrap();
            assert!((found - expected).abs() < 1e-6, "{ratio}: {found}");
        }
        let found = low_ln_kappa(1e4, 1.0).unwrap();
        assert!((found - (1.0 - 2.0_f64.ln())).abs() < 1e-3, "{found}");
    }
}
