//! `ln κ` at and above the crossover temperature from the barrier top alone.
//!
//! The uniform formula takes its shape there from orbits below the crossover. A
//! barrier close to a parabola has none within reach of the surface. The energy
//! that passes at the action `W` below the top is known without them: third and
//! fourth derivatives at the saddle give the first order of the unstable
//! frequency in the energy, in the modes across the path and in the rotation.
//! `docs/derivations/uniform-crossover.md` has the formulas.
//!
//! Everything is in mass-weighted normal modes at the saddle with `ħ = 1`, and
//! `F` is the unstable one. No bar here is a bound.

use ndarray::Array2;

use crate::bend::{combine, dot, gram};
use crate::cbe::SaddleModes;
use crate::cold::{system_motion, ColdSystem};
use crate::degenerate_pair::Paired;
use crate::error::SiError;
use crate::linalg;
use crate::pes::{Pes, Phase};
use crate::soft_mode::ln_erfcx;
use crate::soft_saddle::{Averages, SoftPath, Surroundings};
use crate::spectral::{principal_inertia, ExternalMotion, PI};
use crate::uniform_rate::{CrossoverBar, CrossoverRate};

/// Actions `π ω s²` of the two displacements `s` behind the derivatives.
const STEPS: [f64; 2] = [0.0625, 0.25];
/// Steps for a surface whose products have an error of their own. Each action is
/// that of the last one times the ratio of [`STEPS`].
const LADDER: usize = 6;
/// Fewest of these steps with an estimate and its error.
const FEWEST: usize = 3;
/// Exponent at which the integrals over the action end.
const FALL: f64 = 18.0;
/// Points of these integrals.
const NODES: usize = 4000;
/// Factor between the actions at which the energy is compared with the quartic
/// polynomial.
const SPREAD: f64 = 4.0;
/// `β_c` times the distance from that polynomial at which the comparison ends.
/// The surface can be far from the reaction there.
const FAR: f64 = 3.0;
/// Shares of the parts of the bar, set on 605 rates of barriers along a line and
/// on 12 barriers with a coupled mode, all with an exact rate.
const OPACITY_SHARE: f64 = 0.5;
const ACROSS_SHARE: f64 = 1.25;
const MODES_SHARE: f64 = 0.25;
/// Weight of the distance from the polynomial at a small action, where the
/// reflected and the transmitted wave overlap.
const OVERLAP: f64 = 49.0;
/// `1/A` below which a barrier counts as a parabola. Its orbit at `1.2 β_c` would
/// be hundreds of `k_B T` below the top.
const PARABOLIC: f64 = 1e-3;
/// Largest bar with a value. On the rates behind the shares above, bars between 1
/// and this one were at least 2.7 times the distance from the exact rate. A barrier
/// whose third derivative jumps at the top has a bar of any size, and no value.
/// A parabola keeps its rate with any bar: its shape is known, and it has no orbits
/// that could give the rate instead.
const LARGEST_BAR: f64 = 3.0;
/// Largest `β_c ω_k` of a mode whose own potential at the saddle is integrated.
const SOFT: f64 = 2.0;
/// Share of the integral over a soft mode that is taken as its error.
const SOFT_SHARE: f64 = 0.25;
/// Share of the second order of the stiff modes in the error of the integral over
/// the soft ones.
const STIFF_SHARE: f64 = 1.5;
/// Second order of a soft mode at the crossover above which its own potential is
/// integrated: for the one with the largest, and for the others.
const NOT_HARMONIC: [f64; 2] = [0.02, 0.2];
/// Share of the largest second order from which another mode matters as much. The two
/// directions of a degenerate bend differ by noise.
const AS_LARGE: f64 = 0.97;
/// Largest ratio to `β_c` with a value where a soft mode is held. The uniform
/// factor has a pole at 2.
const COLDEST_HELD: f64 = 1.5;

/// Depths below the saddle, in `k_B T_c`, at which [`is_a_parabola`] compares the slope.
/// A Gaussian barrier fails at the first one unless it is 200 of these high, and at
/// the last one unless it is 50,000 high.
const DEPTHS: [f64; 5] = [4.0, 16.0, 64.0, 256.0, 1024.0];
/// Largest distance of that slope from the one of the parabola, as a share of it. The
/// curvature at the saddle has an error too, and so have forces with noise.
const SAME_SLOPE: f64 = 1e-2;

/// Whether the barrier is a parabola on both sides, as deep down as [`DEPTHS`]. No
/// orbit exists there at any temperature. Any other barrier takes one or two gradients.
pub(crate) fn is_a_parabola<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    modes: &SaddleModes,
) -> Result<bool, SiError> {
    let frame = Frame::new(system, modes);
    if frame.has_one_unstable_mode().is_err() {
        return Ok(false);
    }
    let omega = frame.omega();
    for depth in DEPTHS {
        let far = (depth / (PI * omega)).sqrt();
        for side in [far, -far] {
            let mut at = vec![0.0; frame.len()];
            at[0] = side;
            let (_, slope) = frame.energy_and_slope(pes, system.e_ts, &at)?;
            let along = slope[0] + omega * omega * side;
            let across = slope[1..].iter().map(|slope| slope * slope).sum::<f64>();
            if along.hypot(across.sqrt()) > SAME_SLOPE * omega * omega * far {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Parts of the error estimate of [`BarrierTop::rate`]. None is a bound.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct TopBar {
    /// What the energy along `F` leaves of its quartic polynomial, and what the
    /// zero-point energy across it leaves of its quadratic one.
    pub shape: f64,
    /// Second order in the energy, in the modes and in the rotation.
    pub second_order: f64,
    /// Anharmonicity that `F` passes on to the modes across it. The rate from
    /// the orbits leaves this out, and its bar as well.
    pub across: f64,
    pub numerical: f64,
}

impl TopBar {
    /// The part that a rate from orbits has too.
    pub fn along(&self) -> f64 {
        self.shape + self.second_order + self.numerical
    }

    pub fn total(&self) -> f64 {
        self.along() + self.across
    }

    /// Refuses a barrier whose first order says too little about its rate.
    fn accept(&self, parabolic: bool) -> Result<(), SiError> {
        let total = self.total();
        if total <= LARGEST_BAR || (parabolic && total.is_finite()) {
            return Ok(());
        }
        Err(SiError::runtime(format!(
            "the first order at the saddle leaves ln κ uncertain by {total:.1}, and at most \
             {LARGEST_BAR} is accepted. The shape of the barrier has {:.1} of it, the next order \
             {:.1} and the derivatives {:.1}",
            self.shape,
            self.second_order + self.across,
            self.numerical
        )))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TopRate {
    pub ln_kappa: f64,
    pub bar: TopBar,
    /// Whether the first order leaves the soft modes out, as [`Shift::of_top`]
    /// expects.
    pub without_soft: bool,
    /// Whether the barrier is so close to a parabola that no orbits are within
    /// reach.
    pub parabolic: bool,
}

/// What the integral over the soft modes adds to `ln κ`, and its error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shift {
    /// The uniform factor integrated over these modes, with all that the first
    /// order at the saddle has.
    pub ln_kappa: f64,
    /// Over the rate from the barrier top without these modes.
    pub of_top: f64,
    /// Over a rate that has them to first order, such as the one from orbits.
    pub of_orbits: f64,
    pub error: f64,
}

impl Shift {
    /// Error of `of_orbits` beyond that of `of_top`. It takes a mode out of the rate
    /// in first order, and that order has no bound where the mode is soft.
    pub fn apart(&self) -> f64 {
        (self.of_orbits - self.of_top).abs()
    }
}

impl From<TopRate> for CrossoverRate {
    fn from(top: TopRate) -> Self {
        Self {
            ln_kappa: top.ln_kappa,
            bar: CrossoverBar {
                next_order: top.bar.second_order + top.bar.across,
                continuation: top.bar.shape,
                numerical: top.bar.numerical,
                ..CrossoverBar::default()
            },
            zero_point_push: 0.0,
            neighbours_plain: None,
        }
    }
}

/// Normal modes at the saddle.
pub(crate) struct Frame<'a> {
    x: &'a [f64],
    root: Vec<f64>,
    /// Mass-weighted curvatures. The unstable one is first.
    pub(crate) values: Vec<f64>,
    vectors: Vec<Vec<f64>>,
    /// The other mode of a degenerate bend.
    twins: Vec<Option<usize>>,
}

impl<'a> Frame<'a> {
    fn new(system: &ColdSystem<'a>, modes: &SaddleModes) -> Self {
        let mut order: Vec<usize> = (0..modes.values.len()).collect();
        order.sort_by(|&a, &b| modes.values[a].total_cmp(&modes.values[b]));
        Self {
            x: system.x_ts,
            root: system.masses.iter().map(|mass| mass.sqrt()).collect(),
            values: order.iter().map(|&k| modes.values[k]).collect(),
            vectors: order.iter().map(|&k| modes.vectors[k].clone()).collect(),
            twins: vec![None; order.len()],
        }
    }

    fn has_one_unstable_mode(&self) -> Result<(), SiError> {
        let stable = self.values.iter().skip(1).all(|value| *value > 0.0);
        if self.values.first().is_some_and(|value| *value < 0.0) && stable {
            return Ok(());
        }
        Err(SiError::runtime(
            "the saddle has no single unstable mode with a stable rest",
        ))
    }

    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    pub(crate) fn omega(&self) -> f64 {
        (-self.values[0]).sqrt()
    }

    fn energies<P: Pes>(
        &self,
        pes: &mut P,
        e_ts: f64,
        shifts: &[Vec<f64>],
    ) -> Result<Vec<f64>, SiError> {
        let points: Vec<f64> = shifts.iter().flat_map(|shift| self.at(shift)).collect();
        let answer = pes.try_evaluate(&points, shifts.len(), self.x.len(), 0)?;
        if answer.energy.len() != shifts.len() || answer.energy.iter().any(|e| !e.is_finite()) {
            return Err(SiError::runtime(
                "the surface returned no finite energy near the saddle",
            ));
        }
        Ok(answer.energy.iter().map(|energy| energy - e_ts).collect())
    }

    /// Modes whose own potential is integrated in a free molecule.
    fn soft_modes(&self) -> Vec<usize> {
        let beta_c = 2.0 * PI / self.omega();
        (1..self.len())
            .filter(|&k| beta_c * self.values[k].sqrt() < SOFT)
            .collect()
    }

    /// Whether two modes belong to one degenerate bend.
    fn alike(&self, k: usize, l: usize) -> bool {
        self.twins[k] == Some(l)
    }

    /// Energy above the saddle and slope at the amplitudes `at`, by modes.
    pub(crate) fn energy_and_slope<P: Pes>(
        &self,
        pes: &mut P,
        e_ts: f64,
        at: &[f64],
    ) -> Result<(f64, Vec<f64>), SiError> {
        let x = self.at(&self.combine(at.iter().copied()));
        let answer = pes.try_evaluate(&x, 1, x.len(), 1)?;
        let energy = answer
            .energy
            .first()
            .map_or(f64::NAN, |energy| energy - e_ts);
        let slope = answer
            .gradient
            .as_deref()
            .map(|slope| self.components(slope));
        match slope {
            Some(slope) if energy.is_finite() && slope.iter().all(|v| v.is_finite()) => {
                Ok((energy, slope))
            }
            _ => Err(SiError::runtime(
                "the surface returned no finite force where a soft mode of the saddle is held",
            )),
        }
    }

    /// Mass-weighted Hessian at the amplitudes `at`.
    pub(crate) fn hessian<P: Pes>(&self, pes: &mut P, at: &[f64]) -> Result<Vec<f64>, SiError> {
        let x = self.at(&self.combine(at.iter().copied()));
        let d = x.len();
        let columns = pes.products(&x, &linalg::eye(d), 1, d, d)?;
        let mut hessian = vec![0.0; d * d];
        for a in 0..d {
            for b in 0..d {
                hessian[a * d + b] =
                    0.5 * (columns[a * d + b] + columns[b * d + a]) / (self.root[a] * self.root[b]);
            }
        }
        if hessian.iter().any(|v| !v.is_finite()) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("Hessian at a held soft mode"),
            });
        }
        Ok(hessian)
    }

    /// `hessian` between the normal modes.
    pub(crate) fn in_modes(&self, hessian: &[f64]) -> Vec<f64> {
        let (n, d) = (self.len(), self.root.len());
        let modes: Vec<f64> = (0..d)
            .flat_map(|a| self.vectors.iter().map(move |vector| vector[a]))
            .collect();
        gram(&modes, n, &combine(hessian, d, &modes, n), n)
    }

    /// `hessian` with the modes `kept` as they are at the saddle, coupled to nothing.
    pub(crate) fn without_coupling(&self, mut hessian: Vec<f64>, kept: &[usize]) -> Vec<f64> {
        let d = self.root.len();
        for &k in kept {
            let v = &self.vectors[k];
            let row: Vec<f64> = (hessian.chunks_exact(d)).map(|row| dot(row, v)).collect();
            let own = dot(&row, v) + self.values[k];
            for a in 0..d {
                for b in 0..d {
                    hessian[a * d + b] += own * v[a] * v[b] - row[a] * v[b] - v[a] * row[b];
                }
            }
        }
        hessian
    }

    /// Eigenvalues of `hessian` without the three translations.
    pub(crate) fn without_translations(
        &self,
        hessian: &[f64],
        masses: &[f64],
    ) -> Result<Vec<f64>, SiError> {
        let d = self.root.len();
        let total: f64 = masses.iter().step_by(3).sum();
        // The translations go above every other motion.
        let above = 2.0 * hessian.iter().map(|v| v * v).sum::<f64>().sqrt() / total;
        let mut lifted = hessian.to_vec();
        for a in 0..d {
            for b in (a % 3..d).step_by(3) {
                lifted[a * d + b] += above * self.root[a] * self.root[b];
            }
        }
        let (mut values, _) = linalg::eigh(&lifted, d)?;
        values.truncate(d - 3);
        Ok(values)
    }

    /// Geometry at the mass-weighted displacement `shift`.
    fn at(&self, shift: &[f64]) -> Vec<f64> {
        (self.x.iter().zip(shift).zip(&self.root))
            .map(|((x, s), root)| x + s / root)
            .collect()
    }

    fn combine(&self, amplitudes: impl Iterator<Item = f64>) -> Vec<f64> {
        let mut sum = vec![0.0; self.root.len()];
        for (amplitude, vector) in amplitudes.zip(&self.vectors) {
            for (sum, component) in sum.iter_mut().zip(vector) {
                *sum += amplitude * component;
            }
        }
        sum
    }

    fn components(&self, slope: &[f64]) -> Vec<f64> {
        (self.vectors.iter())
            .map(|vector| {
                (vector.iter().zip(slope).zip(&self.root))
                    .map(|((component, slope), root)| component * slope / root)
                    .sum()
            })
            .collect()
    }

    /// First and second derivative along `direction` of the products with the
    /// modes `asked`, by rows of the asked mode.
    fn along<P: Pes>(
        &self,
        pes: &mut P,
        rest: &Rest,
        direction: &[f64],
        stiffness: f64,
        asked: &[usize],
    ) -> Result<Measured, SiError> {
        let step = |action: f64| (action / (PI * stiffness)).sqrt();
        let both = |action: f64| -> [Vec<f64>; 2] {
            [1.0, -1.0].map(|sign| direction.iter().map(|d| sign * step(action) * d).collect())
        };
        let Rest::Forces(levels) = rest else {
            let shifts: Vec<Vec<f64>> = STEPS.into_iter().flat_map(both).collect();
            let rows = self.products(pes, &shifts, asked)?;
            let at_rest = |k: usize, l: usize| if k == l { self.values[k] } else { 0.0 };
            let jets = [0, 1]
                .map(|which| Jet::new(&rows[2 * which..][..2], asked, step(STEPS[which]), at_rest));
            return Ok(Measured::with_two_steps(jets));
        };
        let mut jets = Vec::with_capacity(levels.len());
        for (level, rest) in levels.iter().enumerate() {
            let action = action_of(level);
            match self.differences(pes, action, &both(action), asked) {
                Ok(rows) => jets.push(Jet::new(&rows, asked, step(action), |k, l| rest[k][l])),
                // The surface may end before the longest step.
                Err(error) if level < FEWEST => return Err(error),
                Err(_) => break,
            }
        }
        Ok(Measured::with_ladder(&jets))
    }

    /// Rows of the Hessian of the modes `asked` at each of `shifts`, from products.
    fn products<P: Pes>(
        &self,
        pes: &mut P,
        shifts: &[Vec<f64>],
        asked: &[usize],
    ) -> Result<Vec<Vec<Vec<f64>>>, SiError> {
        let dof = self.x.len();
        let points: Vec<f64> = shifts.iter().flat_map(|shift| self.at(shift)).collect();
        let mut directions = Vec::with_capacity(asked.len() * points.len());
        for &k in asked {
            for _ in shifts {
                directions.extend((self.vectors[k].iter().zip(&self.root)).map(|(v, r)| v / r));
            }
        }
        let products = pes.products(&points, &directions, shifts.len(), dof, asked.len())?;
        let mut rows = vec![Vec::with_capacity(asked.len()); shifts.len()];
        for (i, product) in products.chunks_exact(dof).enumerate() {
            rows[i % shifts.len()].push(self.components(product));
        }
        Ok(rows)
    }

    /// The same from differences of forces over the step of `action`.
    fn differences<P: Pes>(
        &self,
        pes: &mut P,
        action: f64,
        shifts: &[Vec<f64>],
        asked: &[usize],
    ) -> Result<Vec<Vec<Vec<f64>>>, SiError> {
        let dof = self.x.len();
        let lengths: Vec<f64> = (asked.iter())
            .map(|&k| (action / (PI * self.values[k].abs().sqrt())).sqrt())
            .collect();
        let count = 2 * shifts.len() * asked.len();
        let mut points = Vec::with_capacity(count * dof);
        for shift in shifts {
            for (&k, length) in asked.iter().zip(&lengths) {
                for sign in [1.0, -1.0] {
                    let moved: Vec<f64> = (shift.iter().zip(&self.vectors[k]))
                        .map(|(shift, v)| shift + sign * length * v)
                        .collect();
                    points.extend(self.at(&moved));
                }
            }
        }
        let answer = pes.try_evaluate(&points, count, dof, 1)?;
        let slopes = answer.gradient.unwrap_or_default();
        if slopes.len() != points.len() || slopes.iter().any(|v| !v.is_finite()) {
            return Err(SiError::runtime(
                "the surface returned no finite force near the saddle",
            ));
        }
        let mut rows = vec![Vec::with_capacity(asked.len()); shifts.len()];
        for (i, pair) in slopes.chunks_exact(2 * dof).enumerate() {
            let (ahead, behind) = pair.split_at(dof);
            let length = lengths[i % asked.len()];
            let change: Vec<f64> = (ahead.iter().zip(behind))
                .map(|(a, b)| (a - b) / (2.0 * length))
                .collect();
            rows[i / asked.len()].push(self.components(&change));
        }
        Ok(rows)
    }

    /// The Hessian at the saddle in the way that [`Self::along`] takes it.
    fn rest<P: Pes>(&self, pes: &mut P) -> Result<Rest, SiError> {
        let v: Vec<f64> = (self.vectors[0].iter().zip(&self.root))
            .map(|(v, root)| v / root)
            .collect();
        // A failed answer shows too that the products are measured, see `LooseModes::new`.
        if matches!(pes.independent_product(self.x, &v), Ok(None)) {
            return Ok(Rest::Products);
        }
        let all: Vec<usize> = (0..self.len()).collect();
        let none = [vec![0.0; self.x.len()]];
        let mut levels = Vec::with_capacity(LADDER);
        for level in 0..LADDER {
            match self.differences(pes, action_of(level), &none, &all) {
                Ok(rows) => levels.extend(rows),
                Err(error) if level < FEWEST => return Err(error),
                Err(_) => break,
            }
            if no_better(&levels) {
                break;
            }
        }
        Ok(Rest::Forces(levels))
    }
}

/// Action of a step of the ladder.
fn action_of(level: usize) -> f64 {
    STEPS[0] * (STEPS[1] / STEPS[0]).powi(level as i32)
}

/// Where the rows of the Hessian near the saddle come from.
enum Rest {
    Products,
    /// The products have an error of their own. Differences of forces over a
    /// longer way are then better. These are the rows at the saddle, for each step.
    Forces(Vec<Vec<Vec<f64>>>),
}

impl Rest {
    /// The Hessian between modes `k` and `l` that the differences of forces give,
    /// and the same from the next step.
    fn entry(levels: &[Vec<Vec<f64>>], k: usize, l: usize) -> [f64; 2] {
        let whole: Vec<f64> = (levels.windows(2))
            .map(|pair| extrapolated(pair[0][k][l], pair[1][k][l]))
            .collect();
        settled(&whole)
    }

    /// Give the frame the modes and the curvatures of the Hessian over the longer
    /// way. The noise of the products mixes modes, and it can turn a soft one over.
    fn correct(&mut self, frame: &mut Frame<'_>) -> Result<(), SiError> {
        let Self::Forces(levels) = self else {
            return Ok(());
        };
        let n = frame.len();
        let hessian = Array2::from_shape_fn((n, n), |(k, l)| {
            0.5 * (Self::entry(levels, k, l)[0] + Self::entry(levels, l, k)[0])
        });
        let (values, turn) = linalg::eigh_of(hessian)?;
        let vectors = (0..n)
            .map(|k| {
                (0..frame.x.len())
                    .map(|c| (0..n).map(|l| turn[l * n + k] * frame.vectors[l][c]).sum())
                    .collect()
            })
            .collect();
        self.turn(frame, values, vectors);
        Ok(())
    }

    /// Give the frame both directions of each degenerate bend, see
    /// [`crate::degenerate_pair`].
    fn pair(
        &mut self,
        frame: &mut Frame<'_>,
        system: &ColdSystem<'_>,
        motion: ExternalMotion,
        modes: &SaddleModes,
    ) -> Result<(), SiError> {
        let modes = SaddleModes {
            values: frame.values.clone(),
            vectors: frame.vectors.clone(),
            ..modes.clone()
        };
        let paired = Paired::new(system, motion, &modes)?;
        frame.twins = (0..frame.len())
            .map(|k| paired.partner(k).map(|partner| partner.mode))
            .collect();
        self.turn(frame, paired.values, paired.vectors);
        Ok(())
    }

    /// Go over to modes with these `values` and `vectors` in the same space.
    fn turn(&mut self, frame: &mut Frame<'_>, values: Vec<f64>, vectors: Vec<Vec<f64>>) {
        if let Self::Forces(levels) = self {
            let n = frame.len();
            // Mode `k` of the new frame is the sum of `turn[l][k]` times the old mode `l`.
            let turn: Vec<Vec<f64>> = (frame.vectors.iter())
                .map(|old| {
                    let along = |new: &Vec<f64>| old.iter().zip(new).map(|(a, b)| a * b).sum();
                    vectors.iter().map(along).collect()
                })
                .collect();
            let turned = |row: &dyn Fn(usize) -> f64, k: usize| -> f64 {
                (0..n).map(|l| turn[l][k] * row(l)).sum()
            };
            for level in levels.iter_mut() {
                let half: Vec<Vec<f64>> = (level.iter())
                    .map(|row| (0..n).map(|l| turned(&|i| row[i], l)).collect())
                    .collect();
                *level = (0..n)
                    .map(|k| (0..n).map(|l| turned(&|i| half[i][l], k)).collect())
                    .collect();
            }
        }
        frame.values = values;
        frame.vectors = vectors;
    }

    /// Relative change of the unstable curvature that the differences of forces
    /// give, and the same from the next step.
    fn changes(&self, frame: &Frame<'_>) -> [f64; 2] {
        let Self::Forces(levels) = self else {
            return [0.0; 2];
        };
        Self::entry(levels, 0, 0).map(|value| value / frame.values[0] - 1.0)
    }
}

/// Without the error of the second order in the step.
fn extrapolated(near: f64, far: f64) -> f64 {
    let ratio = STEPS[1] / STEPS[0];
    (ratio * near - far) / (ratio - 1.0)
}

/// The estimate that is closest to the one from the next step, and one that is off
/// by twice that distance. A shorter step has more noise, a longer one more of the
/// higher orders.
fn settled(estimates: &[f64]) -> [f64; 2] {
    (estimates.windows(2))
        .min_by(|a, b| (a[1] - a[0]).abs().total_cmp(&(b[1] - b[0]).abs()))
        .map_or([f64::NAN; 2], |pair| [pair[0], 2.0 * pair[1] - pair[0]])
}

/// Whether the last step moved most curvatures clearly further apart, so that a
/// longer one has nothing to add. From step to step the noise falls by four and the
/// higher orders grow by sixteen.
fn no_better(levels: &[Vec<Vec<f64>>]) -> bool {
    let Some([a, b, c, d]) = levels.last_chunk::<4>() else {
        return false;
    };
    let worse = (0..d.len())
        .filter(|&k| {
            let [first, second, third] =
                [[a, b], [b, c], [c, d]].map(|[near, far]| extrapolated(near[k][k], far[k][k]));
            (third - second).abs() > 2.0 * (second - first).abs()
        })
        .count();
    2 * worse >= d.len()
}

/// Derivatives with their errors.
struct Measured {
    best: Jet,
    /// Another estimate, with other errors.
    other: Jet,
    /// Change of the second derivative between no step and the longer of [`STEPS`],
    /// with the opposite sign.
    beyond: Vec<f64>,
}

impl Measured {
    fn with_two_steps([near, far]: [Jet; 2]) -> Self {
        let mix = |near: &[f64], far: &[f64]| -> Vec<f64> {
            (near.iter().zip(far))
                .map(|(near, far)| extrapolated(*near, *far))
                .collect()
        };
        let best = Jet {
            first: mix(&near.first, &far.first),
            second: mix(&near.second, &far.second),
        };
        Self {
            beyond: (best.second.iter().zip(&far.second))
                .map(|(best, far)| best - far)
                .collect(),
            best,
            other: near,
        }
    }

    fn with_ladder(jets: &[Jet]) -> Self {
        let choose = |pick: fn(&Jet) -> &Vec<f64>| -> [Vec<f64>; 2] {
            let pairs: Vec<[f64; 2]> = (0..pick(&jets[0]).len())
                .map(|i| {
                    let whole: Vec<f64> = (jets.windows(2))
                        .map(|pair| extrapolated(pick(&pair[0])[i], pick(&pair[1])[i]))
                        .collect();
                    settled(&whole)
                })
                .collect();
            [0, 1].map(|which| pairs.iter().map(|pair| pair[which]).collect())
        };
        let beyond = |i: usize| {
            let changes: Vec<f64> = (jets.windows(2).enumerate())
                .map(|(level, pair)| {
                    let apart = action_of(level + 1) - action_of(level);
                    (pair[0].second[i] - pair[1].second[i]) * STEPS[1] / apart
                })
                .collect();
            // It is an error itself, and noise makes the one from the shorter step larger.
            let [near, far] = settled(&changes);
            let next = 0.5 * (near + far);
            if next.abs() < near.abs() {
                next
            } else {
                near
            }
        };
        let [first, other_first] = choose(|jet| &jet.first);
        let [second, other_second] = choose(|jet| &jet.second);
        Self {
            beyond: (0..second.len()).map(beyond).collect(),
            best: Jet { first, second },
            other: Jet {
                first: other_first,
                second: other_second,
            },
        }
    }
}

/// Derivatives of rows of the Hessian along one direction.
#[derive(Clone)]
struct Jet {
    first: Vec<f64>,
    second: Vec<f64>,
}

impl Jet {
    /// From the rows ahead and behind by `step`, with those `at_rest`.
    fn new(
        rows: &[Vec<Vec<f64>>],
        asked: &[usize],
        step: f64,
        at_rest: impl Fn(usize, usize) -> f64,
    ) -> Self {
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for (row, &k) in asked.iter().enumerate() {
            for (l, (a, b)) in rows[0][row].iter().zip(&rows[1][row]).enumerate() {
                first.push((a - b) / (2.0 * step));
                second.push((a + b - 2.0 * at_rest(k, l)) / (step * step));
            }
        }
        Self { first, second }
    }
}

/// How the rotation of a free molecule changes with its modes.
pub(crate) struct Rotor {
    /// Principal moments that belong to a rotation.
    moments: Vec<f64>,
    /// `ζ` between `F` and each mode, for each of the moments.
    coriolis: Vec<Vec<f64>>,
    /// Derivative of the inertia with each mode, over the same axes.
    slopes: Vec<Vec<f64>>,
}

impl Rotor {
    fn new(system: &ColdSystem<'_>, frame: &Frame<'_>) -> Result<Self, SiError> {
        let inertia = principal_inertia(system.x_ts, system.masses)?;
        let kept: Vec<usize> = (0..3)
            .filter(|&axis| inertia.moments[axis] > inertia.floor)
            .collect();
        let axes: Vec<[f64; 3]> = kept.iter().map(|&axis| inertia.axes[axis]).collect();
        let total: f64 = system.masses.iter().step_by(3).sum();
        let centre = [0, 1, 2].map(|c| {
            let weighted = system.x_ts.iter().zip(system.masses).skip(c).step_by(3);
            weighted.map(|(x, mass)| x * mass).sum::<f64>() / total
        });
        let on = |axis: &[f64; 3], v: [f64; 3]| -> f64 { (0..3).map(|c| axis[c] * v[c]).sum() };
        let arms: Vec<[f64; 3]> = (system.x_ts.chunks_exact(3))
            .zip(frame.root.chunks_exact(3))
            .map(|(x, root)| [0, 1, 2].map(|c| (x[c] - centre[c]) * root[c]))
            .collect();
        let atoms = |k: usize| frame.vectors[k].chunks_exact(3).map(|v| [v[0], v[1], v[2]]);
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let coriolis = (axes.iter())
            .map(|axis| {
                (0..frame.len())
                    .map(|k| {
                        atoms(0)
                            .zip(atoms(k))
                            .map(|(f, v)| on(axis, cross(f, v)))
                            .sum()
                    })
                    .collect()
            })
            .collect();
        let slopes = (0..frame.len())
            .map(|k| {
                let mut slope = Vec::with_capacity(axes.len() * axes.len());
                for (i, a) in axes.iter().enumerate() {
                    for (j, b) in axes.iter().enumerate() {
                        let terms = arms.iter().zip(atoms(k)).map(|(arm, v)| {
                            let whole: f64 = (0..3).map(|c| 2.0 * arm[c] * v[c]).sum();
                            let own = if i == j { whole } else { 0.0 };
                            own - on(a, *arm) * on(b, v) - on(a, v) * on(b, *arm)
                        });
                        slope.push(terms.sum());
                    }
                }
                slope
            })
            .collect();
        Ok(Self {
            moments: kept.iter().map(|&axis| inertia.moments[axis]).collect(),
            coriolis,
            slopes,
        })
    }

    /// Volume of the rotations at the amplitudes `at`, and the smallest moment,
    /// both over their values at the saddle.
    pub(crate) fn shape(&self, at: &[f64]) -> Result<[f64; 2], SiError> {
        let n = self.moments.len();
        let mut inertia = vec![0.0; n * n];
        for (i, moment) in self.moments.iter().enumerate() {
            inertia[i * n + i] = *moment;
        }
        for (amplitude, slope) in at.iter().zip(&self.slopes) {
            for (sum, slope) in inertia.iter_mut().zip(slope) {
                *sum += 0.5 * amplitude * slope;
            }
        }
        let (values, _) = linalg::eigh(&inertia, n)?;
        let mut rest = self.moments.clone();
        rest.sort_by(f64::total_cmp);
        let volume = values
            .iter()
            .zip(&rest)
            .map(|(value, rest)| value / rest)
            .product();
        Ok([volume, values[0] / rest[0]])
    }

    /// Slope and half the second derivative of the volume along mode `k`, over the
    /// volume at the saddle. `opening` multiplies what the smallest moment does.
    fn along(&self, k: usize, opening: f64) -> [f64; 2] {
        let n = self.moments.len();
        let smallest = self.smallest();
        let weight = |i: usize| if smallest == Some(i) { opening } else { 1.0 };
        let part = |i: usize, j: usize| {
            0.5 * self.slopes[k][i * n + j] / (self.moments[i] * self.moments[j]).sqrt()
        };
        let (mut slope, mut curvature) = (0.0, 0.0);
        for i in 0..n {
            slope += weight(i) * part(i, i);
            for j in 0..i {
                let both = part(i, i) * part(j, j) - part(i, j).powi(2);
                curvature += weight(i) * weight(j) * both;
            }
        }
        [slope, curvature]
    }

    /// The smallest moment, where it can become zero.
    fn smallest(&self) -> Option<usize> {
        (0..self.moments.len())
            .filter(|_| self.moments.len() == 3)
            .min_by(|&a, &b| self.moments[a].total_cmp(&self.moments[b]))
    }
}

/// First-order terms of the barrier top.
#[derive(Clone, Debug)]
struct Terms {
    omega: f64,
    /// Second derivative of the action with the energy, over `2π/ω`.
    narrowing: f64,
    /// Frequency of each mode across `F` and what `½ coth(β ω_k/2)` multiplies.
    across: Vec<(f64, f64)>,
    /// What the temperature multiplies, without and with the smallest moment
    /// of a molecule whose soft modes are integrated.
    turning: [f64; 2],
    /// Shift of the top in energy.
    lift: f64,
}

struct Value {
    kappa: f64,
    ratio: f64,
    /// First order of the modes and the rotation at this temperature.
    push: f64,
    /// Sum of the squares of its parts.
    squares: f64,
    /// `1/A` with the opacity `A` of an Eckart barrier of the same curvature.
    thinness: f64,
}

impl Terms {
    /// The terms without those of the modes in `soft`. The integral over a soft
    /// mode has the barrier and the other modes at each value of it, so what these
    /// modes pass on at rest is left out too.
    fn new(
        values: &[f64],
        jet: &Jet,
        pulled: &[f64],
        rotor: Option<&Rotor>,
        change: f64,
        soft: &[usize],
    ) -> Self {
        let n = values.len();
        let w2 = -values[0] * (1.0 + change);
        let omega = w2.sqrt();
        let lambda = |k: usize| if k == 0 { -w2 } else { values[k] };
        let third = |k: usize, l: usize| jet.first[k * n + l];
        let slope = |k: usize| third(0, k);
        let apart = |a: f64, b: f64| (a - b).powi(2) + 2.0 * w2 * (a + b) + w2 * w2;
        let narrowing = -(jet.second[0]
            - (0..n)
                .map(|l| {
                    let l2 = lambda(l);
                    let at_rest = if soft.contains(&l) { 0.0 } else { 2.0 / l2 };
                    slope(l).powi(2) * (at_rest + 1.0 / (4.0 * w2 + l2))
                })
                .sum::<f64>())
            / (16.0 * w2);
        let across = (1..n)
            .filter(|k| !soft.contains(k))
            .map(|k| {
                let k2 = lambda(k);
                let mut bent =
                    jet.second[k * n + k] - pulled[k] + 2.0 * slope(k).powi(2) / (k2 + 4.0 * w2);
                for m in 1..n {
                    let m2 = lambda(m);
                    bent += 2.0 * third(k, m).powi(2) * (k2 - w2 - m2) / apart(k2, m2);
                }
                if let Some(rotor) = rotor {
                    for (moment, zeta) in rotor.moments.iter().zip(&rotor.coriolis) {
                        bent += 2.0 * zeta[k].powi(2) / moment * (k2 - w2);
                    }
                }
                let frequency = k2.sqrt();
                (frequency, -bent / (8.0 * PI * omega * frequency))
            })
            .collect();
        let turning = rotor.map_or([0.0; 2], |rotor| {
            let axes = rotor.moments.len();
            let smallest = rotor.smallest().filter(|_| !soft.is_empty());
            let of_axis = |b: usize| -> f64 {
                let tilt: f64 = (0..axes)
                    .map(|x| 0.75 * rotor.slopes[0][b * axes + x].powi(2) / rotor.moments[x])
                    .sum();
                let turn: f64 = (1..n)
                    .filter(|s| !soft.contains(s))
                    .map(|s| {
                        let s2 = lambda(s);
                        rotor.coriolis[b][s].powi(2) * (3.0 * w2 - s2) / (w2 + s2)
                    })
                    .sum();
                let pull: f64 = (0..n)
                    .filter(|s| !soft.contains(s))
                    .map(|s| 0.5 * slope(s) * rotor.slopes[s][b * axes + b] / lambda(s))
                    .sum();
                -0.5 * (tilt + turn + pull) / rotor.moments[b] / (2.0 * PI * omega)
            };
            let sum = |small: bool| -> f64 {
                (0..axes)
                    .filter(|&b| (Some(b) == smallest) == small)
                    .map(of_axis)
                    .sum()
            };
            [sum(false), sum(true)]
        });
        let mut lift = jet.second[0] / (64.0 * w2) + 7.0 / 576.0 * slope(0).powi(2) / (w2 * w2);
        for l in (1..n).filter(|l| !soft.contains(l)) {
            let l2 = lambda(l);
            lift -= 3.0 / 64.0
                * (slope(l).powi(2) / ((4.0 * w2 + l2) * w2)
                    + third(l, l).powi(2) / ((4.0 * l2 + w2) * l2));
            for m in (1..l).filter(|m| !soft.contains(m)) {
                lift += 0.25 * third(l, m).powi(2) / apart(l2, lambda(m));
            }
        }
        Self {
            omega,
            narrowing,
            across,
            turning,
            lift,
        }
    }

    fn beta_c(&self) -> f64 {
        2.0 * PI / self.omega
    }

    fn value(&self, beta: f64) -> Result<Value, SiError> {
        self.value_at(beta, 1.0, 1.0)
    }

    /// The value for a barrier whose frequency is `stretch` times the one here,
    /// with `opening` as the smallest moment at the saddle over its mean along the
    /// soft modes.
    fn value_at(&self, beta: f64, stretch: f64, opening: f64) -> Result<Value, SiError> {
        let beta_c = self.beta_c();
        let ratio = beta / beta_c * stretch;
        let away = 1.0 - ratio;
        let parts = (self.across.iter())
            .map(|(frequency, share)| share * 0.5 / (0.5 * beta * frequency).tanh())
            .chain([(self.turning[0] + opening * self.turning[1]) / beta])
            .map(|part| beta_c * part);
        let (push, squares) = parts.fold((0.0, 0.0), |(sum, squares), part| {
            (sum + part, squares + part * part)
        });
        let thinness = -beta_c * self.narrowing / (PI * PI);
        let lift = beta * self.lift;
        let reach = away - ratio * push;
        let passed = if thinness > 0.0 {
            // The integrand is `(1 + E') e^E` with this exponent `E`.
            let q = 0.25 * ratio * thinness;
            let end = 2.0 * (1.0 + push) / thinness;
            let exponent = -end * (reach + q * end);
            let (low, unit) = (0.5 * reach / q.sqrt(), 0.5 * (PI / q).sqrt());
            let tail = exponent + ln_erfcx(low + q.sqrt() * end)?;
            unit * (ln_erfcx(low)?.exp() - tail.exp()) + exponent.exp_m1()
        } else {
            ratio * (1.0 + push) / reach * (1.0 - 0.5 * thinness / (reach * reach))
        };
        let [j, j1, j2] = without_pole(ratio);
        let kappa =
            passed * lift.exp() + ratio * j * (1.0 + lift) + ratio * push * (j + ratio * j1)
                - 0.25 * ratio * thinness * (2.0 * j1 + ratio * j2);
        let open = push > -1.0 && (thinness > 0.0 || reach > 0.0);
        if !(open && kappa > 0.0 && kappa.is_finite()) {
            return Err(SiError::runtime(
                "the third and fourth derivatives at the saddle are too large for a first order \
                 at this temperature",
            ));
        }
        Ok(Value {
            kappa,
            ratio,
            push,
            squares,
            thinness,
        })
    }
}

/// `π/sin(πρ) - 1/(1 - ρ)` and its first two derivatives in `ρ`, for `ρ` up to 1.
fn without_pole(ratio: f64) -> [f64; 3] {
    let away = 1.0 - ratio;
    if away.abs() < 0.05 {
        let [a, b, c] = [
            PI.powi(2) / 6.0,
            7.0 * PI.powi(4) / 360.0,
            31.0 * PI.powi(6) / 15120.0,
        ];
        let square = away * away;
        return [
            away * (a + square * (b + square * c)),
            -(a + square * (3.0 * b + 5.0 * c * square)),
            away * (6.0 * b + 20.0 * c * square),
        ];
    }
    let (sin, cos) = (PI * ratio).sin_cos();
    [
        PI / sin - 1.0 / away,
        -PI * PI * cos / (sin * sin) - 1.0 / (away * away),
        PI.powi(3) * (1.0 + cos * cos) / sin.powi(3) - 2.0 / away.powi(3),
    ]
}

/// First order at the saddle with the errors of its derivatives.
struct Order {
    terms: Terms,
    /// The same from derivatives with other errors.
    other: Terms,
}

impl Order {
    /// `ln κ` and its numerical error.
    fn value(&self, beta: f64, opening: f64) -> Result<(Value, f64), SiError> {
        let value = self.terms.value_at(beta, 1.0, opening)?;
        let other = self.other.value_at(beta, 1.0, opening)?;
        let numerical = (other.kappa / value.kappa).ln().abs();
        Ok((value, numerical))
    }
}

/// The soft modes of a free molecule at the saddle.
struct Soft {
    now: Choice,
    /// What to integrate instead where a path of `now` cannot be followed, the
    /// first one last.
    instead: Vec<Choice>,
    /// Choices that failed at this temperature, in their order.
    failed: Vec<Choice>,
}

/// The soft modes that are integrated and what the others leave in the error.
struct Choice {
    modes: Vec<usize>,
    paths: Vec<SoftPath>,
    /// Without these modes.
    order: Order,
    stiff: Vec<Alone>,
    /// The modes of every path but the first. Their integral is taken at one place of
    /// the modes before them, so what they do stays in the error.
    later: Vec<Alone>,
    /// A degenerate bend that [`crate::bend`] can integrate in both directions.
    has_pair: bool,
}

impl Soft {
    /// Take the next choice, if there is one.
    fn go_on(&mut self) -> bool {
        let next = self.instead.pop();
        let more = next.is_some();
        if let Some(next) = next {
            self.failed.push(std::mem::replace(&mut self.now, next));
        }
        more
    }

    /// Go back to the first choice.
    fn start_again(&mut self) {
        while let Some(before) = self.failed.pop() {
            self.instead.push(std::mem::replace(&mut self.now, before));
        }
    }

    fn new<P: Pes>(
        pes: &mut P,
        frame: &Frame<'_>,
        rotor: &Rotor,
        e_ts: f64,
        mut order: impl FnMut(&mut P, &[usize]) -> Result<Order, SiError>,
    ) -> Result<Option<Self>, SiError> {
        let candidates = frame.soft_modes();
        if candidates.is_empty() {
            return Ok(None);
        }
        let every = alone(pes, frame, e_ts)?;
        // A stretch that is only heavy stays with the stiff modes.
        let beta_c = 2.0 * PI / frame.omega();
        let sizes: Vec<f64> = (every.iter())
            .map(|one| one.size(beta_c, rotor, 1.0))
            .collect();
        let largest = (candidates.iter()).fold(0.0, |most: f64, &k| most.max(sizes[k - 1]));
        let modes: Vec<usize> = (candidates.into_iter())
            .filter(|&k| {
                let size = sizes[k - 1];
                size > NOT_HARMONIC[0] && (size > NOT_HARMONIC[1] || size >= AS_LARGE * largest)
            })
            .collect();
        let mut choice = |modes: Vec<usize>| {
            let order = order(pes, &modes)?;
            Ok::<_, SiError>(Choice::new(modes, &every, frame, rotor, order))
        };
        let mut single: Vec<Vec<usize>> = Vec::new();
        for &k in &modes {
            if !single.iter().any(|known| known.contains(&k)) {
                let alike = (modes.iter())
                    .copied()
                    .filter(|&l| k == l || frame.alike(k, l));
                single.push(alike.collect());
            }
        }
        single.sort_by(|a, b| sizes[a[0] - 1].total_cmp(&sizes[b[0] - 1]));
        let several = single.len() > 1;
        Ok(Some(Self {
            now: choice(modes)?,
            instead: (single.into_iter())
                .filter(|_| several)
                .map(choice)
                .collect::<Result<_, _>>()?,
            failed: Vec::new(),
        }))
    }
}

impl Choice {
    fn new(
        modes: Vec<usize>,
        every: &[Alone],
        frame: &Frame<'_>,
        rotor: &Rotor,
        order: Order,
    ) -> Self {
        let linear = rotor.moments.len() == 2;
        let twin = |k: usize| (modes.iter().copied()).find(|&l| k != l && frame.alike(k, l));
        // The slowest mode comes first, and the others follow it. Each later path
        // holds the modes before it.
        let paths = (modes.iter().enumerate())
            .filter(|(_, &k)| !linear || twin(k).is_none_or(|twin| k < twin))
            .map(|(i, &k)| SoftPath::new(k, twin(k).filter(|_| linear), modes[..i].to_vec()))
            .collect();
        Self {
            paths,
            order,
            stiff: (every.iter())
                .filter(|one| !modes.contains(&one.mode))
                .cloned()
                .collect(),
            later: (every.iter())
                .filter(|one| modes.contains(&one.mode))
                .filter(|one| one.mode != modes[0])
                .filter(|one| !linear || twin(one.mode) != Some(modes[0]))
                .cloned()
                .collect(),
            has_pair: !linear && modes.iter().any(|&k| twin(k).is_some()),
            modes,
        }
    }
}

/// A mode across `F` on its own.
#[derive(Clone, Debug)]
struct Alone {
    mode: usize,
    frequency: f64,
    /// Sizes of the third and fourth derivative of the energy along it.
    cubic: f64,
    quartic: f64,
}

impl Alone {
    /// Sum of the sizes of what the anharmonicity of the mode and the change of
    /// the moments of inertia along it add to `ln κ` in second order. Its
    /// zero-point part stays out: it hardly moves with the temperature and
    /// belongs to the energy of the saddle.
    fn size(&self, beta: f64, rotor: &Rotor, opening: f64) -> f64 {
        let square = 0.5 / self.frequency / (0.5 * beta * self.frequency).sinh();
        let pull = self.cubic / self.frequency.powi(2);
        let [slope, curvature] = rotor.along(self.mode, opening);
        let own =
            beta * square * (5.0 / 24.0 * (pull * self.frequency).powi(2) + self.quartic / 8.0);
        square * (own + 0.5 * (slope * pull).abs() + 0.5 * slope * slope + curvature.abs())
    }
}

/// The integral over the soft modes at one temperature.
struct Integral {
    ln_kappa: f64,
    error: f64,
    opening: f64,
}

pub(crate) struct BarrierTop<'a> {
    frame: Frame<'a>,
    rotor: Option<Rotor>,
    masses: &'a [f64],
    e_ts: f64,
    order: Order,
    soft: Option<Soft>,
    /// Third derivatives with `F` and any two modes, by rows.
    third: Vec<f64>,
    fourth: f64,
    /// Change of the curvature of each mode across `F` between both steps.
    bends: Vec<f64>,
    /// Actions and the distance of the energy from its polynomial there.
    left: Vec<[f64; 2]>,
    /// Slope of the energy along `F` at the saddle.
    slope: f64,
    ended: bool,
}

impl<'a> BarrierTop<'a> {
    /// Measure the derivatives at the saddle. It takes `8 n - 4` products for `n`
    /// modes, or at most `60 n - 24` forces where the products of the surface have an error
    /// of their own. With `integrate`, the soft modes of a free molecule have
    /// their own potential, which takes `4 n - 4` products or at most `24 n - 24` forces more
    /// for each choice of these modes.
    pub fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'a>,
        modes: &SaddleModes,
        integrate: bool,
    ) -> Result<Self, SiError> {
        if pes.curvature_without_surface_calls() {
            return Err(SiError::runtime(
                "the curvature of a fitted surface is not its own away from the orbit",
            ));
        }
        pes.set_phase(Phase::Saddle);
        let mut frame = Frame::new(system, modes);
        let mut rest = frame.rest(pes)?;
        rest.correct(&mut frame)?;
        frame.has_one_unstable_mode()?;
        let motion = system_motion(system)?;
        rest.pair(&mut frame, system, motion, modes)?;
        let rotor = matches!(motion, ExternalMotion::Molecule { .. })
            .then(|| Rotor::new(system, &frame))
            .transpose()?;
        let n = frame.len();
        let all: Vec<usize> = (0..n).collect();
        let Measured {
            best,
            other,
            beyond,
        } = frame.along(pes, &rest, &frame.vectors[0], frame.omega(), &all)?;
        let [change, change_other] = rest.changes(&frame);
        // What the shift of the modes along `F` does to those across it, and the
        // same with other errors.
        let pulled = |pes: &mut P, held: &[usize]| -> Result<[Vec<f64>; 2], SiError> {
            let pull: Vec<f64> = (0..n)
                .map(|k| match held.contains(&k) {
                    true => 0.0,
                    false => best.first[k] / frame.values[k],
                })
                .collect();
            let size = pull.iter().map(|p| p * p).sum::<f64>().sqrt();
            let mut pulled = [vec![0.0; n], vec![0.0; n]];
            if size > 0.0 && n > 1 {
                let unit: Vec<f64> = pull.iter().map(|p| p / size).collect();
                let stiffness = (unit.iter().zip(&frame.values))
                    .map(|(u, value)| u * u * value.abs())
                    .sum::<f64>()
                    .sqrt();
                let across: Vec<usize> = (1..n).collect();
                let direction = frame.combine(unit.into_iter());
                let jets = frame.along(pes, &rest, &direction, stiffness, &across)?;
                for (row, &k) in across.iter().enumerate() {
                    pulled[0][k] = size * jets.best.first[row * n + k];
                    pulled[1][k] = size * jets.other.first[row * n + k];
                }
            }
            Ok(pulled)
        };
        let order = |pes: &mut P, soft: &[usize]| -> Result<Order, SiError> {
            let [pulled, pulled_other] = pulled(pes, soft)?;
            let of = |jet: &Jet, pulled: &[f64], change: f64| {
                Terms::new(&frame.values, jet, pulled, rotor.as_ref(), change, soft)
            };
            Ok(Order {
                terms: of(&best, &pulled, change),
                other: of(&other, &pulled_other, change_other),
            })
        };
        let whole = order(pes, &[])?;
        let soft = match &rotor {
            Some(rotor) if integrate => Soft::new(pes, &frame, rotor, system.e_ts, order)?,
            _ => None,
        };
        Ok(Self {
            e_ts: system.e_ts,
            masses: system.masses,
            order: whole,
            soft,
            third: best.first.clone(),
            fourth: best.second[0],
            bends: (1..n).map(|k| beyond[k * n + k]).collect(),
            left: Vec::new(),
            slope: 0.0,
            ended: false,
            rotor,
            frame,
        })
    }

    /// Compare the energy along `F` with its polynomial up to the action `end`.
    fn compare<P: Pes>(&mut self, pes: &mut P, end: f64) -> Result<(), SiError> {
        let (omega, beta_c) = (self.order.terms.omega, self.order.terms.beta_c());
        while !self.ended && self.left.last().is_none_or(|[action, _]| *action < end) {
            let action = self
                .left
                .last()
                .map_or(STEPS[0], |[action, _]| SPREAD * action);
            let s = (action / (PI * omega)).sqrt();
            let shift =
                |s: f64| -> Vec<f64> { self.frame.vectors[0].iter().map(|v| s * v).collect() };
            let energies = self
                .frame
                .energies(pes, self.e_ts, &[shift(s), shift(-s)])?;
            let apart: Vec<f64> = ([s, -s].iter().zip(energies))
                .map(|(s, energy)| {
                    let polynomial = s
                        * s
                        * (-0.5 * omega * omega
                            + s * (self.third[0] / 6.0 + s * self.fourth / 24.0));
                    energy - polynomial
                })
                .collect();
            // The saddle of a noisy surface is not quite at rest. The shortest step
            // shows its slope, which is no error of the shape.
            if self.left.is_empty() {
                self.slope = 0.5 * (apart[0] - apart[1]) / s;
            }
            let left =
                0.5 * (apart[0] - self.slope * s).abs() + 0.5 * (apart[1] + self.slope * s).abs();
            self.left.push([action, left]);
            self.ended = beta_c * left > FAR;
        }
        Ok(())
    }

    /// The distance from the polynomial at `action`, between and beyond the
    /// points of [`Self::compare`].
    fn left_at(&self, action: f64) -> f64 {
        let ln = |x: f64| x.max(1e-300).ln();
        let first = [self.left[0][0], self.smooth(0)];
        if action <= first[0] {
            return first[1] * (action / first[0]).powi(3);
        }
        let last = self.left.len() - 1;
        let next = (self.left.iter().position(|[at, _]| *at >= action)).unwrap_or(last);
        if next == 0 {
            return first[1];
        }
        let (a, b) = (self.left[next - 1][0], self.left[next][0]);
        let (low, high) = (self.smooth(next - 1), self.smooth(next));
        (ln(low) + (ln(high) - ln(low)) * (action / a).ln() / (b / a).ln()).exp()
    }

    /// The distance at point `i`. It grows with a power of the action above two, so
    /// what is more than the points beyond allow is noise of the energy.
    fn smooth(&self, i: usize) -> f64 {
        let [action, here] = self.left[i];
        let beyond = (self.left[i + 1..].iter())
            .map(|[further, left]| left * (action / further).powi(2))
            .fold(None, |most: Option<f64>, left| {
                Some(most.map_or(left, |most| most.max(left)))
            });
        beyond.map_or(here, |beyond| here.min(beyond))
    }

    /// `ln κ` at `beta`, at or above the crossover temperature, and what the
    /// integral over the soft modes adds to it. Without a soft mode it adds
    /// nothing.
    pub fn rate<P: Pes>(
        &mut self,
        pes: &mut P,
        beta: f64,
    ) -> Result<(TopRate, Result<Option<Shift>, SiError>), SiError> {
        pes.set_phase(Phase::Saddle);
        let integral = self.integral(pes, beta);
        let opening = match &integral {
            // A degenerate bend is integrated elsewhere, over the whole order.
            Ok(Some(integral)) if self.soft.as_ref().is_some_and(|soft| !soft.now.has_pair) => {
                Some(integral.opening)
            }
            _ => None,
        };
        let top = self.first_order(pes, beta, opening)?;
        let shift = integral.and_then(|integral| {
            integral
                .map(|integral| self.shift(beta, &integral))
                .transpose()
        });
        Ok((top, shift))
    }

    /// The crossover from the curvature that the derivatives were measured with.
    pub fn beta_c(&self) -> f64 {
        self.order.terms.beta_c()
    }

    /// Change of `ln κ` when the saddle is `step` away from the place of the
    /// derivatives. The frequency of the barrier changes in first order.
    pub fn moved_by(&self, beta: f64, step: &[f64]) -> Result<f64, SiError> {
        let terms = &self.order.terms;
        let change: f64 = (self.frame.vectors.iter().zip(&self.third))
            .map(|(vector, third)| {
                let amplitude: f64 = (vector.iter().zip(step).zip(&self.frame.root))
                    .map(|((component, step), root)| component * step * root)
                    .sum();
                third * amplitude
            })
            .sum();
        // The direction of the step is noise, and a steeper barrier changes more.
        let stretch = (1.0 + change.abs() / terms.omega.powi(2)).sqrt();
        let there = terms.value_at(beta, stretch, 1.0).map_err(|_| {
            SiError::runtime(
                "the forces of this surface are too noisy for a rate so close to the crossover \
                 temperature. Tighter convergence of the engine can help",
            )
        })?;
        Ok((there.kappa / terms.value(beta)?.kappa).ln())
    }

    /// What the integral over the soft modes at the saddle adds to a rate from
    /// orbits.
    pub fn soft_shift<P: Pes>(&mut self, pes: &mut P, beta: f64) -> Result<Option<Shift>, SiError> {
        pes.set_phase(Phase::Saddle);
        let integral = self.integral(pes, beta)?;
        integral
            .map(|integral| self.shift(beta, &integral))
            .transpose()
    }

    fn shift(&self, beta: f64, integral: &Integral) -> Result<Shift, SiError> {
        let whole = self.order.terms.value(beta).map(|value| value.kappa.ln());
        let rest = match &self.soft {
            Some(Soft { now, .. }) if !now.has_pair => {
                now.order.value(beta, integral.opening)?.0.kappa.ln()
            }
            _ => whole.clone()?,
        };
        let of_top = integral.ln_kappa - rest;
        Ok(Shift {
            ln_kappa: integral.ln_kappa,
            of_top,
            of_orbits: whole.map_or(f64::INFINITY, |whole| integral.ln_kappa - whole),
            error: SOFT_SHARE * of_top.abs() + integral.error,
        })
    }

    /// Integrate the uniform factor over the soft modes. Where one of several
    /// cannot be followed, the one that matters most has to do, and the others
    /// go into the error.
    /// Every temperature starts with all of them.
    fn integral<P: Pes>(&mut self, pes: &mut P, beta: f64) -> Result<Option<Integral>, SiError> {
        if let Some(soft) = &mut self.soft {
            soft.start_again();
        }
        loop {
            let tried = self.integral_now(pes, beta);
            let more = tried.is_err() && self.soft.as_mut().is_some_and(Soft::go_on);
            if !more {
                return tried;
            }
        }
    }

    fn integral_now<P: Pes>(
        &mut self,
        pes: &mut P,
        beta: f64,
    ) -> Result<Option<Integral>, SiError> {
        let (Some(Soft { now: soft, .. }), Some(rotor)) = (&mut self.soft, &self.rotor) else {
            return Ok(None);
        };
        let around = Surroundings {
            frame: &self.frame,
            rotor,
            e_ts: self.e_ts,
            masses: self.masses,
        };
        let mut all: Vec<Averages> = Vec::with_capacity(soft.paths.len());
        let mut opening = 1.0;
        for path in &mut soft.paths {
            let one = path.averages(pes, &around, beta, opening)?;
            opening *= one.inverse_moment;
            all.push(one);
        }
        // The mode that changes the barrier most has its whole distribution, the
        // others their mean.
        all.sort_by(|a, b| b.spread().total_cmp(&a.spread()));
        let others: f64 = all.iter().skip(1).map(Averages::mean).product();
        let ratio = beta / soft.order.terms.beta_c();
        let mut kappa = 0.0;
        let alone = [[1.0, 1.0]];
        for [weight, frequency] in all.first().map_or(&alone[..], |first| &first.nodes) {
            let stretch = (frequency * others).min(COLDEST_HELD.max(ratio) / ratio);
            if weight.abs() > 1e-12 {
                kappa += weight * soft.order.terms.value_at(beta, stretch, opening)?.kappa;
            }
        }
        if !(kappa > 0.0 && opening.is_finite()) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("integral over a soft mode of the saddle"),
            });
        }
        let stiff: f64 = (soft.stiff.iter())
            .map(|one| one.size(beta, rotor, opening))
            .sum();
        // The second order of a very soft mode has no limit, and its integral has.
        let later: f64 = (soft.later.iter())
            .map(|one| one.size(beta, rotor, opening))
            .map(|size| size / (1.0 + size))
            .sum();
        Ok(Some(Integral {
            ln_kappa: all.iter().map(|one| one.ln_weight).sum::<f64>() + kappa.ln(),
            error: STIFF_SHARE * (stiff + later) + all.iter().map(|one| one.error).sum::<f64>(),
            opening,
        }))
    }

    /// The first order at the saddle. With `opening` it leaves out the soft
    /// modes.
    fn first_order<P: Pes>(
        &mut self,
        pes: &mut P,
        beta: f64,
        opening: Option<f64>,
    ) -> Result<TopRate, SiError> {
        let left_out = (self.soft.as_ref())
            .map_or(&[][..], |soft| &soft.now.modes)
            .to_vec();
        let order = match (&self.soft, opening) {
            (Some(soft), Some(_)) => &soft.now.order,
            _ => &self.order,
        };
        let (value, numerical) = order.value(beta, opening.unwrap_or(1.0))?;
        let across = order.terms.across.clone();
        let (ratio, thinness) = (value.ratio, value.thinness);
        let reach = 1.0 - ratio - ratio * value.push;
        let bend = 0.25 * ratio * thinness.max(0.0);
        let end = if bend > 0.0 {
            2.0 * FALL / (reach + (reach * reach + 4.0 * bend * FALL).sqrt())
        } else {
            FALL / reach
        };
        self.compare(pes, end)?;
        let half: Vec<f64> = (self.frame.values[1..].iter())
            .map(|value| 0.5 * beta * value.sqrt())
            .collect();
        let kept = (1..self.frame.len()).filter(|k| !(opening.is_some() && left_out.contains(k)));
        let zero_point: f64 = (kept.zip(&across))
            .map(|(k, (frequency, _))| self.bends[k - 1] / (8.0 * frequency * half[k - 1].tanh()))
            .sum();
        // It grows with the fourth power of `s`, and `W = π ω s²`.
        let zero_point = zero_point.abs() / (PI * self.order.terms.omega * STEPS[1]);
        let beta_c = self.order.terms.beta_c();
        let (mut shape, mut cubes) = (0.0, 0.0);
        for node in 1..=NODES {
            let u = node as f64 / NODES as f64;
            let w = end * u * u;
            let step = 2.0 * end * u / NODES as f64 * if node == NODES { 0.5 } else { 1.0 };
            let overlap = -w - 2.0 * (-w).exp().ln_1p();
            let weight = ratio
                * step
                * ((overlap + ratio * w * (1.0 + value.push) - bend * w * w).exp()
                    + (overlap - ratio * w).exp());
            shape += weight
                * beta_c
                * (self.left_at(w) * (1.0 + OVERLAP / (w * w)) + zero_point * w * w);
            cubes += weight * w.powi(3);
        }
        let narrowing = if thinness < 0.0 {
            (thinness / (1.0 - ratio).powi(2)).powi(2)
        } else {
            0.0
        };
        let ln_kappa = value.kappa.ln();
        let bar = TopBar {
            shape: shape / value.kappa,
            second_order: OPACITY_SHARE * cubes * thinness * thinness / value.kappa
                + value.push * value.push
                + MODES_SHARE * value.squares
                + narrowing,
            across: ACROSS_SHARE * self.passed_on(beta, &half, &left_out),
            numerical,
        };
        let parabolic = thinness.abs() < PARABOLIC;
        bar.accept(parabolic)?;
        Ok(TopRate {
            ln_kappa,
            bar,
            without_soft: opening.is_some(),
            parabolic,
        })
    }

    /// Anharmonicity of the modes across `F` that its third derivatives make.
    fn passed_on(&self, beta: f64, half: &[f64], soft: &[usize]) -> f64 {
        let n = self.frame.len();
        let w2 = self.order.terms.omega.powi(2);
        let third = |k: usize, l: usize| self.third[k * n + l];
        let mut sum = 0.0;
        for k in 1..n {
            if soft.contains(&k) {
                continue;
            }
            let k2 = self.frame.values[k];
            let z = half[k - 1];
            let own =
                third(k, k).powi(2) * (8.0 * k2 + 3.0 * w2) / (16.0 * k2 * w2 * (4.0 * k2 + w2));
            sum += own * 0.25 * (1.0 / z.tanh().powi(2) + 1.0 / z.sinh().powi(2));
            for l in 1..k {
                if soft.contains(&l) {
                    continue;
                }
                let l2 = self.frame.values[l];
                let apart = (k2 - l2).powi(2) + 2.0 * w2 * (k2 + l2) + w2 * w2;
                let pair = third(k, k) * third(l, l) / w2
                    + 2.0 * third(k, l).powi(2) * (w2 + k2 + l2) / apart;
                sum += pair / (4.0 * (k2 * l2).sqrt()) * 0.25 / (z.tanh() * half[l - 1].tanh());
            }
        }
        (beta * sum).abs()
    }
}

/// Every mode across `F` on its own, from two energies each.
fn alone<P: Pes>(pes: &mut P, frame: &Frame<'_>, e_ts: f64) -> Result<Vec<Alone>, SiError> {
    let step = |k: usize| (STEPS[1] / (PI * frame.values[k].sqrt())).sqrt();
    let shifts: Vec<Vec<f64>> = (1..frame.len())
        .flat_map(|k| [step(k), -step(k)].map(|s| (k, s)))
        .map(|(k, s)| frame.vectors[k].iter().map(|v| s * v).collect())
        .collect();
    let energies = frame.energies(pes, e_ts, &shifts)?;
    Ok(((1..frame.len()).zip(energies.chunks_exact(2)))
        .map(|(mode, pair)| {
            let (s, value) = (step(mode), frame.values[mode]);
            Alone {
                mode,
                frequency: value.sqrt(),
                cubic: (3.0 * (pair[0] - pair[1]) / s.powi(3)).abs(),
                quartic: (12.0 * (pair[0] + pair[1] - value * s * s) / s.powi(4)).abs(),
            }
        })
        .collect())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::pes::PesDeriv;
    use crate::uniform_rate::{crossover_beta_of, known_saddle};
    use crate::{ColdOptions, CrossoverFamily};

    /// Energy, gradient and Hessian at one point.
    pub(crate) type Point = (f64, Vec<f64>, Vec<f64>);

    /// An analytic surface that counts its products.
    struct Surface<F> {
        at: F,
        products: usize,
    }

    impl<F: Fn(&[f64]) -> Point> Surface<F> {
        fn new(at: F) -> Self {
            Self { at, products: 0 }
        }
    }

    impl<F: Fn(&[f64]) -> Point> Pes for Surface<F> {
        fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let points: Vec<Point> = xs.chunks_exact(n_dof).map(&self.at).collect();
            let all =
                |pick: fn(&Point) -> &Vec<f64>| points.iter().flat_map(pick).copied().collect();
            PesDeriv {
                energy: points.iter().map(|point| point.0).collect(),
                gradient: (deriv >= 1).then(|| all(|point| &point.1)),
                hessian: (deriv >= 2).then(|| all(|point| &point.2)),
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.products += 1;
            let (_, _, hessian) = (self.at)(x);
            Ok(hessian
                .chunks_exact(x.len())
                .map(|row| row.iter().zip(v).map(|(h, v)| h * v).sum())
                .collect())
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// `a(x) + b(x) y + c(x) y²` from the values and derivatives of the three.
    fn plane([a, b, c]: [[f64; 3]; 3], y: f64) -> Point {
        let along = |k: usize| a[k] + y * (b[k] + y * c[k]);
        let mixed = b[1] + 2.0 * y * c[1];
        (
            along(0),
            vec![along(1), b[0] + 2.0 * y * c[0]],
            vec![along(2), mixed, mixed, 2.0 * c[0]],
        )
    }

    fn times(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[0] * b[0],
            a[1] * b[0] + a[0] * b[1],
            a[2] * b[0] + 2.0 * a[1] * b[1] + a[0] * b[2],
        ]
    }

    /// `tanh(x/a)` and `sech²(x/a)`.
    fn step_and_peak(x: f64, a: f64) -> [[f64; 3]; 2] {
        let t = (x / a).tanh();
        let s = 1.0 - t * t;
        let step = [t, s / a, -2.0 * t * s / (a * a)];
        let square = times(step, step);
        [step, [s, -square[1], -square[2]]]
    }

    fn system<'a>(masses: &'a [f64], x_ts: &'a [f64], e_ts: f64, molecule: bool) -> ColdSystem<'a> {
        ColdSystem {
            masses,
            x_ts,
            e_ts,
            molecule,
            periodic: false,
        }
    }

    fn top_of<'a, P: Pes>(pes: &mut P, system: &ColdSystem<'a>) -> (BarrierTop<'a>, f64) {
        let modes = known_saddle(pes, system, &mut None).expect("modes");
        let beta_c = crossover_beta_of(&modes).expect("an unstable mode");
        let top = BarrierTop::new(pes, system, &modes, system.molecule).expect("derivatives");
        (top, beta_c)
    }

    #[test]
    fn a_parabola_has_its_exact_rate_at_every_temperature_above_the_crossover() {
        let mut surface = Surface::new(|x: &[f64]| {
            plane(
                [[-0.5 * x[0] * x[0], -x[0], -1.0], [0.0; 3], [4.5, 0.0, 0.0]],
                x[1],
            )
        });
        let (masses, origin) = ([1.0, 1.0], [0.0, 0.0]);
        let system = system(&masses, &origin, 0.0, false);
        let (mut top, beta_c) = top_of(&mut surface, &system);
        for ratio in [0.9999, 0.99, 0.5, 0.1, 0.0125] {
            let (rate, shift) = top.rate(&mut surface, ratio * beta_c).expect("a rate");
            let exact = (PI * ratio / (PI * ratio).sin()).ln();
            let off = (rate.ln_kappa - exact).abs();
            assert!(off <= 1e-6 + rate.bar.total(), "{ratio}: {rate:?}, {exact}");
            assert!(rate.bar.total() < 1e-3, "{ratio}: {rate:?}");
            assert!(matches!(shift, Ok(None)));
        }
    }

    /// `exp(-u² - c|u|³)`, whose first order at the top says nothing about the rate.
    #[test]
    fn a_barrier_whose_third_derivative_jumps_has_no_rate() {
        for (opacity, c) in [(8.0, 0.5), (8.0, 1.5), (20.0, 1.5)] {
            let height: f64 = opacity / (2.0 * PI);
            let length = (2.0 * height).sqrt();
            let mut surface = Surface::new(move |x: &[f64]| {
                let u = x[0] / length;
                let value = height * (-u * u - c * u.abs().powi(3)).exp();
                let slope = 2.0 * u + 3.0 * c * u * u.abs();
                let bend = slope * slope - 2.0 - 6.0 * c * u.abs();
                let barrier = [
                    value,
                    -value * slope / length,
                    value * bend / length.powi(2),
                ];
                plane([barrier, [0.0; 3], [4.5, 0.0, 0.0]], x[1])
            });
            let (masses, origin) = ([1.0, 1.0], [0.0, 0.0]);
            let system = system(&masses, &origin, 0.0, false);
            let (mut top, beta_c) = top_of(&mut surface, &system);
            for ratio in [0.999, 0.8, 0.5] {
                let refused = top.rate(&mut surface, ratio * beta_c);
                assert!(refused.is_err(), "{opacity} {c} {ratio}: {refused:?}");
            }
        }
    }

    /// A saddle in the wrong place has another barrier frequency.
    #[test]
    fn a_step_away_from_the_saddle_changes_the_rate_by_the_barrier_frequency() {
        const SLOPE: f64 = 0.05;
        let mut surface = Surface::new(|x: &[f64]| {
            let barrier = [-0.5 * x[0] * x[0], -x[0], -1.0];
            plane([barrier, barrier.map(|v| SLOPE * v), [4.5, 0.0, 0.0]], x[1])
        });
        let (masses, origin) = ([1.0, 1.0], [0.0, 0.0]);
        let system = system(&masses, &origin, 0.0, false);
        let (top, beta_c) = top_of(&mut surface, &system);
        let exact = |ratio: f64| (PI * ratio / (PI * ratio).sin()).ln();
        for ratio in [0.5, 0.9] {
            // The sign of the step is noise, so the larger change counts.
            let expected = exact(ratio * (1.0 + SLOPE * 0.2_f64).sqrt()) - exact(ratio);
            for step in [[0.0, 0.2], [0.0, -0.2]] {
                let moved = top.moved_by(ratio * beta_c, &step).expect("a change");
                assert!((moved / expected - 1.0).abs() < 0.1, "{moved} {expected}");
            }
            let along = top.moved_by(ratio * beta_c, &[0.2, 0.0]).expect("a change");
            assert!(along.abs() < 1e-6, "{along}");
        }
    }

    /// `(ω_s, ω_r, width, opacity, c1, c2)` and exact `ln κ` at `β/β_c` of 0.3,
    /// 0.5, 0.7, 0.9 and 0.99, from coupled-channel scattering.
    type Coupled = ([f64; 6], [f64; 5]);

    const COUPLED: [Coupled; 3] = [
        (
            [
                17.354288295182243,
                24.80831851607596,
                0.9892362380620832,
                28.674893145461358,
                -0.4499424465239027,
                -0.20051178986004958,
            ],
            [0.1170, 0.3517, 0.7403, 1.3476, 1.7219],
        ),
        (
            [
                9.125297770392102,
                11.312607875158076,
                1.1864985029381454,
                20.73918032074162,
                -0.20972131845567932,
                0.2268596180004473,
            ],
            [0.1370, 0.4136, 0.8514, 1.5131, 1.9085],
        ),
        (
            [
                27.061841041388142,
                17.11174808218877,
                1.034313196314292,
                13.73220653503379,
                -0.6557490564859717,
                -0.1853196605975881,
            ],
            [0.2109, 0.5732, 1.1606, 2.0567, 2.5899],
        ),
    ];

    #[test]
    fn the_barrier_top_and_the_orbits_agree_with_scattering_and_with_each_other() {
        let mut both = 0;
        for ([side, far, width, opacity, first, second], exact) in COUPLED {
            let a = (2.0 * opacity).sqrt() / (2.0 * PI);
            let b = width * a;
            let mut surface = Surface::new(|x: &[f64]| {
                let [t, s] = step_and_peak(x[0], a);
                let [_, q] = step_and_peak(x[0], b);
                let scaled = |c: f64, f: [f64; 3]| f.map(|f| c * f);
                let linear = scaled(opacity * first * side.sqrt(), times(times(t, t), s));
                let mut stiffness = scaled(0.5 * (side * side - far * far), q);
                stiffness[0] += 0.5 * far * far;
                let tilt = scaled(opacity * second * side, times(t, s));
                let sum = [0, 1, 2].map(|k| stiffness[k] + tilt[k]);
                plane([scaled(opacity, s), linear, sum], x[1])
            });
            let (masses, origin) = ([1.0, 1.0], [0.0, 0.0]);
            let system = system(&masses, &origin, opacity, false);
            let (mut top, beta_c) = top_of(&mut surface, &system);
            let family = CrossoverFamily::new(&mut surface, &system, beta_c, ColdOptions::default)
                .expect("orbits");
            for (ratio, exact) in [0.3, 0.5, 0.7, 0.9, 0.99].into_iter().zip(exact) {
                let beta = ratio * beta_c;
                let Ok((rate, _)) = top.rate(&mut surface, beta) else {
                    assert!(ratio > 0.95, "side {side}, ratio {ratio}");
                    continue;
                };
                let place = format!("side {side}, ratio {ratio}: {rate:?}, exact {exact}");
                assert!((rate.ln_kappa - exact).abs() <= rate.bar.total(), "{place}");
                // Orbits below the crossover do not fix the rate of every barrier above it.
                let Ok(orbits) = family.uniform(beta) else {
                    continue;
                };
                both += 1;
                assert!(
                    (rate.ln_kappa - orbits.ln_kappa).abs()
                        <= rate.bar.total() + orbits.bar.total(),
                    "{place}, orbits {orbits:?}"
                );
            }
        }
        assert!(both >= 8, "{both} rows with both rates");
    }

    /// Transfer of an atom between two others, over the three distances: a barrier
    /// in the difference of the bonds, a well for each bond, and one more function
    /// of the distance between the ends.
    pub(crate) struct Molecule {
        masses: [f64; 3],
        /// Place of the last atom, with the middle one at the origin.
        saddle: [f64; 2],
        top: [f64; 2],
        bond: f64,
        depth: f64,
        ranges: [f64; 2],
        ends: [f64; 3],
    }

    /// C + DC at a bent saddle of 142 degrees.
    const CARBON: Molecule = Molecule {
        masses: [12.0, 2.014_101_78, 12.0],
        saddle: [1.890_565_024_842_636, 0.649_204_776_188_862_3],
        top: [0.178_736_091_613_431, 0.728_186_530_960_525_1],
        bond: 1.998_925_449_981_731_5,
        depth: 0.161_759_323_505_140_33,
        ranges: [1.066_477_138_062_605_2, 1.079_101_001_034_313_4],
        ends: [
            3.781_130_049_685_272,
            -0.015_635_422_777_105_175,
            0.522_913_092_851_019_8,
        ],
    };

    /// O + HO at 142 degrees. Its stretch is a second soft mode.
    pub(crate) const OXYGEN: Molecule = Molecule {
        masses: [15.994_914_6, 1.007_825_03, 15.994_914_6],
        saddle: [1.561_585_365_489_251_8, 0.535_494_146_144_062_7],
        top: [0.160_699_547_440_483_1, 0.646_370_799_068_272_7],
        bond: 1.650_849_125_227_608,
        depth: 0.147_658_878_258_592_95,
        ranges: [0.931_005_162_382_839_3, 1.006_778_614_055_487_3],
        ends: [
            3.123_170_730_978_503_5,
            -0.004_616_976_233_686_062,
            0.770_211_710_418_902_5,
        ],
    };

    impl Molecule {
        pub(crate) fn masses(&self) -> Vec<f64> {
            (self.masses.iter())
                .flat_map(|mass| [mass * 1822.8885; 3])
                .collect()
        }

        pub(crate) fn saddle(&self) -> [f64; 9] {
            let [x, y] = self.saddle;
            [-x, y, 0.0, 0.0, 0.0, 0.0, x, y, 0.0]
        }
    }

    pub(crate) fn bent(molecule: &Molecule, x: &[f64]) -> Point {
        let gauss = |u: f64, height: f64, width: f64| {
            let (w, value) = (
                width * width,
                height * (-0.5 * u * u / (width * width)).exp(),
            );
            [value, -u / w * value, (u * u / w - 1.0) / w * value]
        };
        let morse = |u: f64, depth: f64, range: f64| {
            let decay = (-range * u).exp();
            let rest = 1.0 - decay;
            [
                depth * rest * rest,
                2.0 * depth * range * decay * rest,
                2.0 * depth * range * range * decay * (2.0 * decay - 1.0),
            ]
        };
        const PAIRS: [[usize; 2]; 3] = [[0, 1], [1, 2], [0, 2]];
        let ends = PAIRS.map(|[i, j]| [0, 1, 2].map(|c| x[3 * i + c] - x[3 * j + c]));
        let r = ends.map(|d| d.iter().map(|d| d * d).sum::<f64>().sqrt());
        let Molecule {
            top,
            bond,
            depth,
            ranges,
            ends: [apart, height, width],
            ..
        } = *molecule;
        let terms = [
            (gauss(r[0] - r[1], top[0], top[1]), [1.0, -1.0, 0.0]),
            (morse(r[0] - bond, depth, ranges[0]), [1.0, 0.0, 0.0]),
            (morse(r[1] - bond, depth, ranges[1]), [0.0, 1.0, 0.0]),
            (gauss(r[2] - apart, height, width), [0.0, 0.0, 1.0]),
        ];
        // Derivatives of each distance.
        let sign = |atom: usize, pair: usize| match PAIRS[pair] {
            [i, _] if i == atom => 1.0,
            [_, j] if j == atom => -1.0,
            _ => 0.0,
        };
        let slope = |pair: usize, l: usize| sign(l / 3, pair) * ends[pair][l % 3] / r[pair];
        let (mut energy, mut gradient, mut hessian) = (0.0, vec![0.0; 9], vec![0.0; 81]);
        for ([value, first, second], share) in terms {
            energy += value;
            let along: Vec<f64> = (0..9)
                .map(|l| (0..3).map(|pair| share[pair] * slope(pair, l)).sum())
                .collect();
            for l in 0..9 {
                gradient[l] += first * along[l];
                for m in 0..9 {
                    let curved: f64 = (0..3)
                        .map(|pair| {
                            let same = f64::from(u8::from(l % 3 == m % 3));
                            let both = sign(l / 3, pair) * sign(m / 3, pair) * same;
                            share[pair] * (both - slope(pair, l) * slope(pair, m)) / r[pair]
                        })
                        .sum();
                    hessian[9 * l + m] += second * along[l] * along[m] + first * curved;
                }
            }
        }
        (energy, gradient, hessian)
    }

    #[test]
    fn the_integral_over_a_soft_bend_agrees_with_a_path_integral() {
        let (masses, saddle) = (CARBON.masses(), CARBON.saddle());
        let mut surface = Surface::new(|x: &[f64]| bent(&CARBON, x));
        let system = system(&masses, &saddle, bent(&CARBON, &saddle).0, true);
        let (mut top, beta_c) = top_of(&mut surface, &system);
        for (ratio, reference, bend_counts) in [
            (0.7, 0.672, false),
            (0.5, 0.215, true),
            (0.35, 0.002, true),
            (0.2, -0.098, true),
        ] {
            let (rate, shift) = top.rate(&mut surface, ratio * beta_c).expect("a rate");
            let shift = shift
                .expect("the bend can be followed")
                .expect("a soft bend");
            assert!(rate.without_soft);
            let (ln_kappa, bar) = (rate.ln_kappa + shift.of_top, rate.bar.total() + shift.error);
            let place = format!("{ratio}: {ln_kappa} +- {bar} against {reference}, {rate:?}");
            assert!((ln_kappa - reference).abs() <= bar, "{place}");
            assert!(bar < 0.25, "{place}");
            if bend_counts {
                assert!(rate.ln_kappa - reference > rate.bar.total(), "{place}");
            }
        }
        // The points of the path serve every hotter temperature.
        let known = surface.products;
        top.rate(&mut surface, 0.1 * beta_c)
            .expect("a rate")
            .1
            .expect("a shift");
        assert!(
            surface.products <= known + 400,
            "{} more",
            surface.products - known
        );
    }

    /// Modes that are integrated, and what is left to try instead.
    fn choices(top: &BarrierTop<'_>) -> (usize, usize) {
        let soft = top.soft.as_ref().expect("soft modes");
        (soft.now.modes.len(), soft.instead.len())
    }

    fn off<P: Pes>(top: &mut BarrierTop<'_>, pes: &mut P, beta: f64, reference: f64) -> [f64; 2] {
        let (rate, shift) = top.rate(pes, beta).expect("a rate");
        let shift = shift.expect("a mode can be followed").expect("a shift");
        [
            rate.ln_kappa + shift.of_top - reference,
            rate.bar.total() + shift.error,
        ]
    }

    /// The bend and the stretch are both soft and coupled. Either path would have the
    /// whole coupling with the other mode relaxed.
    #[test]
    fn two_soft_modes_have_their_coupling_once() {
        let (masses, saddle) = (OXYGEN.masses(), OXYGEN.saddle());
        let mut surface = Surface::new(|x: &[f64]| bent(&OXYGEN, x));
        let system = system(&masses, &saddle, bent(&OXYGEN, &saddle).0, true);
        let (mut top, beta_c) = top_of(&mut surface, &system);
        for (ratio, reference) in [(0.7, -0.058), (0.5, -0.469), (0.35, -0.704)] {
            let [off, bar] = off(&mut top, &mut surface, ratio * beta_c, reference);
            assert!(off.abs() <= 0.15 && bar < 1.0, "{ratio}: {off} +- {bar}");
        }
        // Which temperatures the paths were made for makes no difference.
        for ratio in [0.7, 0.35] {
            let (mut again, _) = top_of(&mut surface, &system);
            let alone = off(&mut again, &mut surface, ratio * beta_c, 0.0);
            let listed = off(&mut top, &mut surface, ratio * beta_c, 0.0);
            for (alone, listed) in alone.into_iter().zip(listed) {
                assert!((alone - listed).abs() < 0.01, "{ratio}: {alone} {listed}");
            }
        }
        assert_eq!(choices(&top), (2, 2));
        // Away from the saddle the bend is coupled to the stretch and to `F`. Held at
        // the saddle it keeps its curvature and is coupled to nothing.
        let frame = &top.frame;
        let bend = top.soft.as_ref().expect("soft modes").now.modes[0];
        let mut at = vec![0.0; frame.len()];
        at[bend] = 0.5 / frame.values[bend].powf(0.25);
        let hessian = frame.hessian(&mut surface, &at).expect("a Hessian");
        let row = |hessian: &[f64]| {
            let inside = frame.in_modes(hessian);
            inside[bend * frame.len()..][..frame.len()].to_vec()
        };
        let coupling = |row: Vec<f64>| {
            let others = row.iter().enumerate().filter(|(k, _)| *k != bend);
            others.fold(0.0, |most: f64, (_, value)| most.max(value.abs()))
        };
        let held = row(&frame.without_coupling(hessian.clone(), &[bend]));
        assert!((held[bend] / frame.values[bend] - 1.0).abs() < 1e-6);
        assert!(coupling(held) < 1e-6 * coupling(row(&hessian)));
    }

    /// Where one of two soft modes cannot be followed, the other one is still
    /// integrated, and the error holds what is left out.
    #[test]
    fn a_soft_mode_that_cannot_be_followed_leaves_the_other_one() {
        let (masses, saddle) = (OXYGEN.masses(), OXYGEN.saddle());
        let mut surface = Surface::new(|x: &[f64]| bent(&OXYGEN, x));
        let system = system(&masses, &saddle, bent(&OXYGEN, &saddle).0, true);
        let (mut top, beta_c) = top_of(&mut surface, &system);
        assert_eq!(choices(&top), (2, 2));
        // The saddle is no longer one where the unstable mode is held.
        let soft = top.soft.as_mut().expect("soft modes");
        soft.now.paths.push(SoftPath::new(0, None, Vec::new()));
        for (ratio, reference) in [(0.7, -0.058), (0.5, -0.469), (0.35, -0.704)] {
            let [off, bar] = off(&mut top, &mut surface, ratio * beta_c, reference);
            assert!(off.abs() <= bar && bar < 1.6, "{ratio}: {off} +- {bar}");
        }
        assert_eq!(choices(&top), (1, 1));
        // The next temperature tries both again.
        top.soft.as_mut().expect("soft modes").start_again();
        assert_eq!(choices(&top), (2, 2));
    }

    #[test]
    fn the_estimate_between_noise_and_higher_orders_is_taken() {
        let of = |noise: f64, higher: f64| -> Vec<f64> {
            (0..6)
                .map(|level| {
                    let step = 4.0_f64.powi(level);
                    let sign = if level % 2 == 0 { 1.0 } else { -1.0 };
                    1.0 + sign * noise / step + higher * step
                })
                .collect()
        };
        for (noise, higher) in [(0.1, 0.0), (0.0, 1e-3), (0.1, 1e-4), (1e-3, 1e-3)] {
            let [value, other] = settled(&of(noise, higher));
            let off = (value - 1.0).abs();
            assert!(
                off <= 1.5 * (other - value).abs(),
                "{noise} {higher}: {value} {other}"
            );
            assert!(off < 0.02, "{noise} {higher}: {value} {other}");
        }
    }

    /// A parabola with a soft mode across it whose forces have an error that jumps
    /// with the geometry. Its products are differences of them over a short step.
    struct Noisy {
        noise: f64,
        forces: usize,
    }

    const CURVATURES: [f64; 2] = [-1.0e-4, 1.0e-6];

    impl Noisy {
        fn force_error(&self, x: &[f64], component: u64) -> f64 {
            let mut bits = x.iter().fold(component, |hash, x| {
                (hash ^ x.to_bits())
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .rotate_left(29)
            });
            bits ^= bits >> 31;
            bits = bits.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            self.noise * (2.0 * (bits >> 11) as f64 / (1_u64 << 53) as f64 - 1.0)
        }
    }

    impl Pes for Noisy {
        fn evaluate(&mut self, xs: &[f64], n_points: usize, _: usize, deriv: u8) -> PesDeriv {
            let mut energy = Vec::new();
            let mut gradient = Vec::new();
            for x in xs.chunks_exact(2) {
                energy.push(0.5 * (CURVATURES[0] * x[0] * x[0] + CURVATURES[1] * x[1] * x[1]));
                for i in 0..2 {
                    gradient.push(CURVATURES[i] * x[i] + self.force_error(x, i as u64));
                }
            }
            if deriv >= 1 {
                self.forces += n_points;
            }
            PesDeriv {
                energy,
                gradient: (deriv >= 1).then_some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            const STEP: f64 = 0.5;
            let mut at = |sign: f64| {
                let moved: Vec<f64> = (x.iter().zip(v))
                    .map(|(x, v)| x + sign * STEP * v)
                    .collect();
                self.evaluate(&moved, 1, 2, 1).gradient.expect("a gradient")
            };
            let (ahead, behind) = (at(1.0), at(-1.0));
            Ok((ahead.iter().zip(&behind))
                .map(|(a, b)| (a - b) / (2.0 * STEP))
                .collect())
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            self.product(x, v).map(Some)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    #[test]
    fn the_bar_holds_the_noise_of_the_forces() {
        let (masses, origin) = ([1.0, 1.0], [0.0, 0.0]);
        let system = system(&masses, &origin, 0.0, false);
        for noise in [1e-9, 1e-8] {
            let mut surface = Noisy { noise, forces: 0 };
            let modes = known_saddle(&mut surface, &system, &mut None).expect("modes");
            surface.forces = 0;
            let mut top = BarrierTop::new(&mut surface, &system, &modes, false).expect("a top");
            // What the documentation says, and one more product.
            assert!(surface.forces <= 60 * 2 - 24 + 2, "{}", surface.forces);
            let exact_beta_c = 2.0 * PI / (-CURVATURES[0]).sqrt();
            for ratio in [0.98, 0.7, 0.2, 0.02] {
                let (rate, _) = top
                    .rate(&mut surface, ratio * exact_beta_c)
                    .expect("a rate");
                let exact = (PI * ratio / (PI * ratio).sin()).ln();
                let place = format!("{noise} {ratio}: {rate:?}, exact {exact}");
                assert!((rate.ln_kappa - exact).abs() <= rate.bar.total(), "{place}");
                assert!(rate.bar.total() < 0.1, "{place}");
            }
        }
    }

    /// Whether `along`, with a mode across it that is `coupling` times `x²` away from
    /// its minimum, counts as a parabola, and the gradients that this took.
    fn counts_as_a_parabola(along: impl Fn(f64) -> [f64; 3], coupling: f64) -> (bool, usize) {
        let gradients = std::cell::Cell::new(0);
        let mut surface = Surface::new(|x: &[f64]| {
            gradients.set(gradients.get() + 1);
            let shift = [
                -coupling * x[0] * x[0],
                -2.0 * coupling * x[0],
                -2.0 * coupling,
            ];
            plane([along(x[0]), shift, [0.5, 0.0, 0.0]], x[1])
        });
        let system = system(&[1.0; 2], &[0.0; 2], along(0.0)[0], false);
        let modes = known_saddle(&mut surface, &system, &mut None).expect("modes");
        gradients.set(0);
        let found = is_a_parabola(&mut surface, &system, &modes).expect("gradients");
        (found, gradients.get())
    }

    #[test]
    fn only_a_barrier_that_never_bends_counts_as_a_parabola() {
        let parabola = |x: f64| [-0.5 * x * x, -x, -1.0];
        assert_eq!(counts_as_a_parabola(parabola, 0.0), (true, 10));
        assert_eq!(counts_as_a_parabola(parabola, 0.1), (false, 1));
        // `V''` is -1 at the top of each, and `k_B T_c` is 1/2π.
        let gauss = |height: f64| {
            move |x: f64| {
                let top = height * (-0.5 * x * x / height).exp();
                [
                    top,
                    -x * top / height,
                    (x * x / height - 1.0) * top / height,
                ]
            }
        };
        for (opacity, gradients) in [(5.0, 1), (60.0, 1), (1000.0, 3)] {
            let found = counts_as_a_parabola(gauss(opacity / (2.0 * PI)), 0.0);
            assert_eq!(found, (false, gradients), "{opacity}");
        }
        // The same top as the parabola, and flat from 100 `k_B T_c` down.
        let cut = (200.0 / (2.0 * PI)).sqrt();
        let flat = |x: f64| match x.abs() < cut {
            true => parabola(x),
            false => [-0.5 * cut * cut, 0.0, 0.0],
        };
        assert!(!counts_as_a_parabola(flat, 0.0).0);
        let one_side = |x: f64| if x > 0.0 { parabola(x) } else { flat(x) };
        assert!(!counts_as_a_parabola(one_side, 0.0).0);
    }

    /// The orbits of a parabola would be searched for without end.
    #[test]
    fn a_wide_bar_refuses_every_barrier_but_a_parabola() {
        let bar = |numerical: f64| TopBar {
            numerical,
            ..TopBar::default()
        };
        assert!(bar(0.9 * LARGEST_BAR).accept(false).is_ok());
        assert!(bar(1.1 * LARGEST_BAR).accept(false).is_err());
        assert!(bar(1.1 * LARGEST_BAR).accept(true).is_ok());
        assert!(bar(f64::INFINITY).accept(true).is_err());
    }
}
