//! Molecules that are straight, almost straight and bent, in one rate.
//!
//! A straight molecule has a pair of equal bends: a plane with the distance `r` from the line and
//! an angle about it, in mass-weighted lengths. Where the molecule is bent, `r` has a minimum at
//! `r0`. One bend stays a vibration along `r`, and the other is the turn about the long axis with
//! the moment of inertia `r0^2`. That turn times a harmonic bend holds only as long as `r0` is
//! large against the width of the bend.
//!
//! A smooth surface is even in `r`, so its lowest form is
//!
//! ```text
//! V = c r^2 / 2 + a r^4,   a = (k - t) / (8 r0^2),   c = (3 t - k) / 2
//! ```
//!
//! with the curvatures `k` along `r` and `t` for the turn about the axis at `r0`. A bent molecule
//! at its minimum has `t = 0`, and the barrier at the line is `k r0^2 / 8`. A straight molecule
//! that a file has a little off its line has `t = k`. It is on its line before a rate begins, see
//! [`on_line`](super::on_line).
//! The partition function of this form over that of the turn and the harmonic bend is the factor
//! of [`BendPlane::correction`]. Its classical value for `t = 0` is
//! `(1 + erf(sqrt(k r0^2 / (8 k_B T)))) / 2`.
//!
//! A straight molecule has `c` from its file and not `a`. At a straight crossing point the larger
//! part of `a` comes from the states: where one state is softer than the other against the bend,
//! the two are equal in energy at other bond lengths once the molecule bends. Bonds of the
//! lengths of the file and the shift `b r^2` of the gap give
//!
//! ```text
//! a = b^2 / (2 g K^-1 g) + s a_w,
//! ```
//!
//! with the difference `g` of the gradients, the second derivatives `K` of the crossing point,
//! the share `s` of the reactant in it, and `a_w` of the bent reactant in place of the fourth
//! order of its state here. That order is not known for the product, which the error has.
//!
//! A path spends most of its time in the cold near the reactant, so the zero-point levels of both
//! structures cancel in the rate of the harmonic bends. The factor of one of them alone would
//! bring back a shift that no exact rate has. So both structures have their factors, or neither
//! has.
//!
//! The volume of the turns and the angular factor of the rigid motions are left out in every
//! partition function, because they cancel in a rate. When only one of the two structures is
//! straight, [`log_extra_turn`](crate::nonadiabatic_lobatto::log_extra_turn) has what they leave.

use std::f64::consts::{LN_2, PI};

use ndarray::Array2;
use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

use super::on_line::{log_change_along_path, log_change_of_pair, Pair};
use super::wide_bend::Bend;
use super::INVERSE_CM;
use crate::error::SiError;
use crate::linalg;
use crate::nonadiabatic_lobatto::{row_major, RigidSplit};
use crate::soft_mode::{erfcx, ln_radial_quartic};

/// Barrier at the line over the larger of `k_B T` and the quantum of the bend, from which on the
/// turn and the harmonic bend are enough. The classical factor is 0.999 there.
const HIGH: f64 = 5.0;
/// The same for a rate with two bent structures, when both are that high. The rate has their
/// quotient, and nearly all of the factor cancels.
const BOTH_HIGH: f64 = 3.0;
/// Largest part of the vibrations with a falling energy in the softness of a bend. The curvature
/// along the bend has no value where they have more.
const FALLING: f64 = 0.01;
/// Share of the logarithm of the factor that its error has, because the form is only the lowest
/// one.
const FORM_ERROR: f64 = 0.5;
/// Largest change of `ln k` that is left open before there is no number.
const LARGEST_OPEN: f64 = 0.5;
/// Quantum of the bend over `k_B T` up to which the first quantum correction is enough.
const CLASSICAL: f64 = 0.5;
/// The same for a straight crossing point, whose fourth order has an error of its own.
const SEAM_ERROR: f64 = 0.1;
/// Relative difference of the two curvatures of a straight molecule a little off its line.
const SAME: f64 = 0.03;
/// Relative step of a curvature for the slope of a factor. The partition function has rounding
/// and the end of its basis, which a smaller step would bring out.
const SMALL: f64 = 1e-3;
/// Relative size of the last levels and momenta in the partition function.
const LAST: f64 = 1e-10;
/// Change of the logarithm of the partition function with a larger basis.
const CONVERGED: f64 = 1e-7;
const LARGEST_BASIS: usize = 240;
/// Barrier at the line over the quantum of the bend from which on the first order in `1 / r0^2`
/// takes the place of the levels, which need a large basis there.
const FEW_QUANTA: f64 = 12.0;

/// What a rate has for one of its structures close to a line.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct AlmostStraight {
    /// Energy of the straight molecule above the structure, in `cm^-1`.
    ///
    /// Not a number where the integral over the bend ends before the line.
    pub barrier_cm1: f64,
    /// Logarithm of the partition function of the bend and the turn about the axis, over that of
    /// a harmonic bend and a rigid rotation.
    pub ln_factor: f64,
    pub ln_error: f64,
}

/// The factor at one structure, before it is known whether it is certain enough for a rate.
#[derive(Clone, Copy, Debug, Default)]
struct Correction {
    barrier: f64,
    ln_factor: f64,
    /// What the second derivatives leave open in `ln k`.
    open: f64,
    /// Relative change of the large moments of inertia over the width of the bend.
    wide: f64,
}

/// The two structures of a rate where one of them is close to a line. `reactant.is_some()` and
/// `crossing.is_some()` say whether the rate has the factor of this structure, and [`needed`] does
/// not.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct NearLine {
    pub reactant: Option<AlmostStraight>,
    pub crossing: Option<AlmostStraight>,
    /// Whether the factors are from the energies along the whole bend, see
    /// [`bend_integral`](super::bend_integral), and not from the second derivatives.
    pub over_all_angles: bool,
    #[serde(skip)]
    error: f64,
    /// Whether the error is the factor of one structure, which the rate does not have because the
    /// other one has no value.
    #[serde(skip)]
    left_out: bool,
    /// The bends of straight structures that are too wide for the harmonic vibration, where the
    /// rate has no factor for them.
    #[serde(skip)]
    wide: [Option<Bend>; 2],
    /// Whether the harmonic bends are too wide where the rate has the integral over them.
    #[serde(skip)]
    soft: [bool; 2],
}

impl NearLine {
    /// Of the bends at the reactant and in the crossing, each at its inverse temperature, where
    /// they are [`needed`]. An error is the reason why there is no rate. The integral over the bend
    /// of a straight crossing on the surfaces of engines needs none of this for the crossing, so
    /// where it `may_follow` the reason is left out and the reactant keeps its factor.
    pub(super) fn new(
        planes: [Option<&BendPlane>; 2],
        needed: bool,
        betas: [f64; 2],
        may_follow: bool,
    ) -> Result<Self, SiError> {
        let (place, alone) = match planes {
            [Some(reactant), Some(crossing)] if needed => {
                return Self::of_both([reactant, crossing], betas, may_follow);
            }
            [Some(reactant), None] => (0, reactant),
            [None, Some(crossing)] => (1, crossing),
            _ => return Ok(Self::default()),
        };
        let followed = place == 0 && may_follow;
        if !followed && alone.is_higher_than(HIGH, betas[place]) {
            return Ok(Self::default());
        }
        let found = alone.correction(None, betas[place])?;
        if let Some(found) = &found {
            alone.require(place, found)?;
        }
        Ok(match found {
            Some(own) if followed => Self {
                reactant: Some(own.into()),
                error: own.open + own.wide,
                ..Self::default()
            },
            Some(own) => Self {
                error: own.ln_factor.abs(),
                left_out: true,
                ..Self::default()
            },
            None => Self::default(),
        })
    }

    /// With the integrals over the bends of both structures.
    pub(super) fn over_all_angles([reactant, crossing]: [AlmostStraight; 2]) -> Self {
        Self {
            reactant: Some(reactant),
            crossing: Some(crossing),
            over_all_angles: true,
            error: blue_norm2(&[reactant.ln_error, crossing.ln_error]),
            ..Self::default()
        }
    }

    /// With what the times of a path change at the crossing, and what this leaves open.
    pub(super) fn moved_by_path(mut self, [change, open]: [f64; 2]) -> Self {
        if let Some(crossing) = &mut self.crossing {
            crossing.ln_factor += change;
            crossing.ln_error += open;
            self.error += open;
        }
        self
    }

    fn of_both(
        planes: [&BendPlane; 2],
        betas: [f64; 2],
        may_follow: bool,
    ) -> Result<Self, SiError> {
        let of = |place: usize| planes[place].correction(Some(planes[1 - place]), betas[place]);
        let mut found = [of(0)?, of(1)?];
        // Both bends make the molecule shorter and have the same form, so the errors of two bent
        // structures cancel as their factors do.
        if let ([Some(reactant), Some(crossing)], true) =
            (&found, planes.iter().all(|plane| plane.is_bent()))
        {
            let both = Correction {
                open: (reactant.open - crossing.open).abs(),
                wide: (reactant.wide - crossing.wide).abs(),
                ..*reactant
            };
            planes[0].require(0, &both)?;
            return Ok(Self {
                reactant: Some((*reactant).into()),
                crossing: Some((*crossing).into()),
                error: both.open + both.wide,
                ..Self::default()
            });
        }
        for (place, own) in found.iter_mut().enumerate() {
            let Some(correction) = own else {
                continue;
            };
            match planes[place].require(place, correction) {
                Err(_) if place == 1 && planes[1].is_straight() && may_follow => *own = None,
                known => known?,
            }
        }
        Ok(Self {
            reactant: found[0].map(AlmostStraight::from),
            crossing: found[1].map(AlmostStraight::from),
            error: found.iter().flatten().map(|own| own.open + own.wide).sum(),
            ..Self::default()
        })
    }

    /// The error that belongs to the crossing, and with [`Self::without_crossing`] goes with it.
    pub(super) fn without_crossing(self) -> Self {
        Self {
            crossing: None,
            error: self.reactant.map_or(0.0, |own| own.ln_error),
            wide: [self.wide[0], None],
            soft: [self.soft[0], false],
            ..self
        }
    }

    /// With the harmonic `bends` of the structures that are straight. A bend with a factor has its
    /// fourth order in it.
    pub(super) fn with_bends(self, bends: [Option<Bend>; 2]) -> Self {
        let [reactant, crossing] = bends.map(|bend| bend.filter(Bend::is_wide));
        Self {
            soft: [&reactant, &crossing].map(|bend| self.over_all_angles && bend.is_some()),
            wide: [
                reactant.filter(|_| self.reactant.is_none()),
                crossing.filter(|_| self.crossing.is_none()),
            ],
            ..self
        }
    }

    pub(super) fn has_wide_bend(&self) -> bool {
        self.wide.iter().any(Option::is_some)
    }

    /// The same with those that have an integral.
    pub(super) fn has_soft_bend(&self) -> bool {
        self.has_wide_bend() || self.soft.contains(&true)
    }

    /// Refuses a harmonic bend that is wider than the sphere.
    pub(super) fn require_bends(&self, elements: &[String]) -> Result<(), SiError> {
        let bends = self.wide.iter().enumerate();
        bends
            .filter_map(|(place, bend)| Some(bend.as_ref()?.require(place, elements)))
            .collect()
    }

    /// With the error of the bend of the crossing `plane` along a path with these times on the
    /// reactant and the product. See [`BendPlane::open_along_path`].
    pub(super) fn along_path(mut self, plane: Option<&BendPlane>, times: [f64; 2]) -> Self {
        if let (Some(crossing), Some(plane)) = (&mut self.crossing, plane) {
            let open = plane.open_along_path(times);
            crossing.ln_error += open;
            self.error += open;
        }
        self
    }

    /// Logarithm of the factor of the rate.
    pub(super) fn ln_factor(&self) -> f64 {
        let of = |place: Option<AlmostStraight>| place.map_or(0.0, |place| place.ln_factor);
        of(self.crossing) - of(self.reactant)
    }

    /// Infinite with a bend whose width is open.
    pub(super) fn ln_error(&self) -> f64 {
        match self.has_wide_bend() {
            true => f64::INFINITY,
            false => self.error,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.reactant.is_none() && self.crossing.is_none()
    }

    /// What a row says about an error from here that is large.
    pub(super) fn warning(&self, elements: &[String]) -> String {
        if self.has_wide_bend() {
            let bends = self.wide.iter().enumerate();
            let bends =
                bends.filter_map(|(place, bend)| Some(bend.as_ref()?.warning(place, elements)));
            return bends.collect::<Vec<_>>().join("; ");
        }
        let by = exp_certified(self.error);
        if self.over_all_angles {
            return format!(
                "the rate has the integral over the bend, which gives the factor {:.2}, with \
                 harmonic bonds. Their next order can make it wrong by a factor of {by:.1}, or the \
                 quantum of the bend",
                exp_certified(self.ln_factor())
            );
        }
        if self.left_out {
            return format!(
                "the reactant or the crossing point is almost straight, and the energy of the \
                 other one falls along its bend. The factor for the fourth order of the bend is \
                 known for one of them only, so the rate has none and can be wrong by a factor of \
                 {by:.1}"
            );
        }
        format!(
            "the reactant or the crossing point is almost straight. The rate has the fourth order \
             of its bend from the second derivatives, which gives the factor {:.2} and can be \
             wrong by a factor of {by:.1}",
            exp_certified(self.ln_factor())
        )
    }
}

/// Whether the reactant and the crossing need their factors in place of the harmonic bend and the
/// turn at `beta`. Both have one as soon as one of them needs it, also where the other one is far
/// from a line. A rate at one energy is an integral over temperatures, which has no value for a
/// function with a step, so it takes one answer for all of them. Whether a rate really has the
/// factor of a structure is in [`NearLine`], for example `crossing.is_some()`.
pub(super) fn needed(planes: [Option<&BendPlane>; 2], beta: f64) -> bool {
    let known = planes.iter().all(Option::is_some);
    let high = |plane: &BendPlane| plane.is_bent() && plane.is_higher_than(BOTH_HIGH, beta);
    known && !planes.into_iter().flatten().all(high)
}

impl From<Correction> for AlmostStraight {
    fn from(found: Correction) -> Self {
        Self {
            barrier_cm1: found.barrier / INVERSE_CM,
            ln_factor: found.ln_factor,
            ln_error: found.open + found.wide,
        }
    }
}

/// The plane of the bends at one structure of a free molecule, in mass-weighted atomic units.
#[derive(Clone, Copy, Debug)]
pub(super) enum BendPlane {
    Straight {
        /// Curvature of the softest bend.
        softest: f64,
        /// The larger moment of inertia.
        inertia: f64,
        seam: Option<Seam>,
    },
    Bent {
        /// `r0^2`, the moment of inertia about the long axis.
        square: f64,
        /// Curvature along `r`, with all other directions at their lowest point.
        along: f64,
        /// Curvature of the turn about the axis.
        across: f64,
        /// The next moment of inertia.
        inertia: f64,
        /// Curvatures of the two states along `r`, at a crossing.
        states: Option<[f64; 2]>,
    },
}

/// The two states at a crossing point, in mass-weighted coordinates.
pub(super) struct States<'a> {
    pub hessians: [&'a Array2<f64>; 2],
    /// Difference of the gradients.
    pub normal: &'a [f64],
    /// Share of the reactant in the second derivatives of the crossing point.
    pub share: f64,
}

/// Fourth order of the bend in a crossing, as far as the states give it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Seam {
    quartic: f64,
    share: f64,
}

impl Seam {
    /// `bend` is a step off the line by one, and `softness` is `g K^-1 g`.
    fn new(
        x: &[f64],
        masses: &[f64],
        states: &States<'_>,
        bend: &[f64],
        softness: f64,
    ) -> Result<Self, SiError> {
        let axis = axis_of(x)?;
        let place = |atom: usize| exact_dot_f64(&x[3 * atom..3 * atom + 3], &axis);
        let mut order: Vec<usize> = (0..x.len() / 3).collect();
        order.sort_by(|&i, &j| place(i).total_cmp(&place(j)));
        // Along the line the atoms follow the bend, so that the bonds keep their lengths.
        let mut follow = vec![0.0; x.len()];
        let mut shift = 0.0;
        for pair in order.windows(2) {
            let step = |k: usize| {
                let [from, to] = [3 * pair[0] + k, 3 * pair[1] + k];
                bend[to] / masses[to].sqrt() - bend[from] / masses[from].sqrt()
            };
            let away: f64 = (0..3).map(|k| step(k).powi(2)).sum();
            shift -= away / (2.0 * (place(pair[1]) - place(pair[0])));
            for k in 0..3 {
                let to = 3 * pair[1] + k;
                follow[to] = masses[to].sqrt() * shift * axis[k];
            }
        }
        let [reactant, product] = states.hessians.map(|hessian| along(hessian, bend));
        let gap = 0.5 * (reactant - product) + exact_dot_f64(states.normal, &follow);
        Ok(Self {
            quartic: gap * gap / (2.0 * softness),
            share: states.share,
        })
    }
}

/// Second derivative along `direction`.
fn along(hessian: &Array2<f64>, direction: &[f64]) -> f64 {
    let rows = hessian.rows().into_iter();
    let force: Vec<f64> = rows
        .map(|row| exact_dot_f64(&row.to_vec(), direction))
        .collect();
    exact_dot_f64(&force, direction)
}

/// The atoms from their centre of mass, in mass-weighted coordinates.
fn from_centre(x: &[f64], masses: &[f64]) -> Vec<[f64; 3]> {
    let mass: Vec<f64> = masses.iter().step_by(3).copied().collect();
    let total = exact_sum_f64(&mass);
    let centre = [0, 1, 2].map(|k| {
        let values: Vec<f64> = x.iter().skip(k).step_by(3).copied().collect();
        exact_dot_f64(&values, &mass) / total
    });
    (x.chunks_exact(3).zip(&mass))
        .map(|(atom, mass)| [0, 1, 2].map(|k| mass.sqrt() * (atom[k] - centre[k])))
        .collect()
}

/// Row-major sum of the squares of these places.
fn spread_of(atoms: &[[f64; 3]]) -> Vec<f64> {
    let mut spread = vec![0.0; 9];
    for atom in atoms {
        for k in 0..3 {
            for l in 0..3 {
                spread[3 * k + l] += atom[k] * atom[l];
            }
        }
    }
    spread
}

/// The distances of the atoms from the long axis and the same turned about it by a right angle,
/// in mass-weighted coordinates, with the two smallest moments of inertia.
fn off_axis(x: &[f64], masses: &[f64]) -> Result<([Vec<f64>; 2], [f64; 2]), SiError> {
    let atoms = from_centre(x, masses);
    // The molecule is longest along the last direction, which has the smallest moment.
    let (spreads, axes) = linalg::eigh(&spread_of(&atoms), 3)?;
    let axis = [axes[2], axes[5], axes[8]];
    let mut off = [Vec::with_capacity(x.len()), Vec::with_capacity(x.len())];
    for atom in &atoms {
        let part = exact_dot_f64(atom, &axis);
        let away = [0, 1, 2].map(|k| atom[k] - part * axis[k]);
        off[0].extend(away);
        off[1].extend([0, 1, 2].map(|k| {
            let (l, m) = ((k + 1) % 3, (k + 2) % 3);
            axis[l] * away[m] - axis[m] * away[l]
        }));
    }
    let smallest = exact_dot_f64(&off[0], &off[0]);
    Ok((off, [smallest, spreads[2] + spreads[0]]))
}

/// Moment of inertia of a bent molecule about its long axis, in mass-weighted units. `None` for
/// a straight one with its five rigid motions.
pub(super) fn moment_about_axis(
    x: &[f64],
    masses: &[f64],
    split: &RigidSplit,
) -> Result<Option<f64>, SiError> {
    if split.modes == 5 || x.len() < 9 {
        return Ok(None);
    }
    let (_, [smallest, _]) = off_axis(x, masses)?;
    Ok(Some(smallest))
}

/// Moments of inertia in mass-weighted units, the one about the long axis first. It is zero for a
/// straight molecule.
pub(super) fn principal_moments(x: &[f64], masses: &[f64]) -> Result<[f64; 3], SiError> {
    let spreads = linalg::eigvalsh_values(&spread_of(&from_centre(x, masses)), 3)?;
    Ok([
        spreads[0] + spreads[1],
        spreads[0] + spreads[2],
        spreads[1] + spreads[2],
    ])
}

/// Logarithm of the partition function of the turn about an axis with this moment of inertia.
pub(super) fn log_turn(moment: f64, beta: f64) -> f64 {
    0.5 * ln_certified(2.0 * PI * moment / beta)
}

impl BendPlane {
    /// Of a structure with the mass-weighted Hessian `hessian` of its state, or of its crossing
    /// of the two `states`. `None` for two atoms, and without a bend that is stable.
    pub fn new(
        x: &[f64],
        masses: &[f64],
        split: &RigidSplit,
        hessian: &Array2<f64>,
        states: Option<&States<'_>>,
    ) -> Result<Option<Self>, SiError> {
        if x.len() < 9 {
            return Ok(None);
        }
        let ([away, turn], [square, inertia]) = off_axis(x, masses)?;
        let inside = |direction: &[f64]| -> Vec<f64> {
            let columns = split.internal.columns().into_iter();
            columns
                .map(|column| exact_dot_f64(&column.to_vec(), direction))
                .collect()
        };
        let mut matrix = split.reduce(hessian);
        let n = matrix.nrows();
        let across = states.map(|states| inside(states.normal));
        let softness = match &across {
            Some(across) => {
                let (curvatures, modes) = linalg::eigh(&row_major(&matrix), n)?;
                let shares: Vec<f64> = (0..n)
                    .map(|k| {
                        let mode: Vec<f64> = modes.iter().skip(k).step_by(n).copied().collect();
                        exact_dot_f64(&mode, across).powi(2) / curvatures[k]
                    })
                    .collect();
                exact_sum_f64(&shares)
            }
            None => f64::NAN,
        };
        let seam = |bend: &[f64]| {
            states
                .map(|states| Seam::new(x, masses, states, bend, softness))
                .transpose()
        };
        if let Some(across) = &across {
            // Free of the direction across the crossing, which gets the curvature zero.
            let size = exact_dot_f64(across, across);
            let rows = matrix.rows().into_iter();
            let side: Vec<f64> = rows
                .map(|row| exact_dot_f64(&row.to_vec(), across) / size)
                .collect();
            let both = exact_dot_f64(&side, across) / size;
            for ((i, j), value) in matrix.indexed_iter_mut() {
                *value += both * across[i] * across[j] - across[i] * side[j] - side[i] * across[j];
            }
        }
        let (curvatures, modes) = linalg::eigh(&row_major(&matrix), n)?;
        let mode = |k: usize| -> Vec<f64> { modes.iter().skip(k).step_by(n).copied().collect() };
        let is_across = |mode: &[f64]| {
            across.as_ref().is_some_and(|across| {
                exact_dot_f64(mode, across).powi(2) > 0.5 * exact_dot_f64(across, across)
            })
        };
        let vibrations = (0..n)
            .map(|k| (curvatures[k], mode(k)))
            .filter(|(_, mode)| !is_across(mode));
        if split.modes == 5 {
            let Some((softest, bend)) = pair_of_bends(vibrations, split, &axis_of(x)?) else {
                return Ok(None);
            };
            return Ok(Some(Self::Straight {
                softest,
                inertia,
                seam: seam(&bend)?,
            }));
        }
        let radius = square.sqrt();
        let unit = |direction: &[f64]| direction.iter().map(|d| d / radius).collect::<Vec<_>>();
        let away = unit(&away);
        let outward = inside(&away);
        let (held, falling): (Vec<_>, Vec<_>) = vibrations
            .map(|(curvature, mode)| (curvature, exact_dot_f64(&mode, &outward).powi(2)))
            .partition(|(curvature, _)| *curvature > 0.0);
        let softness_of = |vibrations: &[(f64, f64)]| {
            let parts = vibrations.iter().map(|(w, share)| share / w.abs());
            exact_sum_f64(&parts.collect::<Vec<_>>())
        };
        let softness = softness_of(&held);
        // A held product falls along a vibration that often has no part in the bend.
        if !(softness_of(&falling) <= FALLING * softness) {
            return Ok(None);
        }
        Ok(Some(Self::Bent {
            square,
            along: 1.0 / softness,
            across: along(hessian, &unit(&turn)),
            inertia,
            states: states.map(|states| states.hessians.map(|hessian| along(hessian, &away))),
        }))
    }

    /// What [`NearLine::ln_factor`] has from the second derivatives here. The rest is geometry.
    fn curvatures(&self) -> Vec<f64> {
        match self {
            Self::Straight { softest, seam, .. } => {
                let of_seam = seam.map(|seam| [seam.quartic, seam.share]);
                [*softest]
                    .into_iter()
                    .chain(of_seam.into_iter().flatten())
                    .collect()
            }
            Self::Bent { along, across, .. } => vec![*along, *across],
        }
    }

    /// Small changes of [`Self::curvatures`].
    fn steps(&self) -> Vec<f64> {
        match self {
            Self::Straight { softest, seam, .. } => {
                let of_seam = seam.map(|seam| [seam.quartic.abs().max(f64::MIN_POSITIVE), 1.0]);
                let sizes = [*softest].into_iter().chain(of_seam.into_iter().flatten());
                sizes.map(|size| SMALL * size).collect()
            }
            // At a minimum there is no curvature across.
            Self::Bent { along, .. } => vec![SMALL * along; 2],
        }
    }

    /// With `step` added to one of [`Self::curvatures`].
    fn changed(mut self, k: usize, step: f64) -> Self {
        match (&mut self, k) {
            (Self::Straight { softest, .. }, 0) => *softest += step,
            (Self::Straight { seam, .. }, _) => {
                if let Some(seam) = seam {
                    *[&mut seam.quartic, &mut seam.share][k - 1] += step;
                }
            }
            (Self::Bent { along, across, .. }, _) => *[along, across][k] += step,
        }
        self
    }

    /// Frequency of the harmonic bend.
    pub(super) fn quantum(&self) -> f64 {
        match self {
            Self::Straight { softest, .. } => softest.sqrt(),
            Self::Bent { along, .. } => along.sqrt(),
        }
    }

    pub fn is_straight(&self) -> bool {
        matches!(self, Self::Straight { .. })
    }

    /// The two bends of a straight molecule a little off its line. A molecule that is bent,
    /// however little, has next to no curvature for the turn about its axis.
    pub fn off_line(&self) -> Option<Pair> {
        match self {
            Self::Bent {
                square,
                along,
                across,
                ..
            } if (along - across).abs() <= SAME * along => Some(Pair {
                curvatures: [*along, *across],
                fourth_order: (along - across) / (8.0 * square),
            }),
            _ => None,
        }
    }

    /// What the bend of a crossing leaves open in `ln k` where it can be straight. The bend and
    /// the turn have the curvatures of one place, and a path has those of both states.
    fn open_along_path(&self, times: [f64; 2]) -> f64 {
        match self {
            Self::Bent {
                along,
                states: Some(states),
                ..
            } if !self.is_bent() => log_change_along_path(*along, *states, times),
            _ => 0.0,
        }
    }

    /// The quartic term of a bent molecule.
    fn quartic(&self) -> Option<f64> {
        match self {
            Self::Bent {
                square,
                along,
                across,
                ..
            } => Some(((along - across) / (8.0 * square)).max(0.0)),
            Self::Straight { .. } => None,
        }
    }

    /// Whether the lowest level is not in the bent shape: the molecule can be straight, or its
    /// energy at the line is below the quantum of the bend. The turn about the
    /// axis is a part of the bends then, also for an energy without rotation. This does not
    /// depend on the temperature, so an integral over temperatures has no step from it.
    pub fn turns_in_its_bend(&self) -> bool {
        match self {
            Self::Bent { square, along, .. } => {
                !self.is_bent() || along * square / 8.0 < along.sqrt()
            }
            Self::Straight { .. } => false,
        }
    }

    /// Whether the second derivatives show that the molecule is bent.
    fn is_bent(&self) -> bool {
        match self {
            Self::Bent { along, across, .. } => across.abs() <= 0.5 * along,
            Self::Straight { .. } => false,
        }
    }

    /// Whether the turn and the harmonic bend are enough from `barriers` times the larger of
    /// `k_B T` and the quantum of the bend on.
    fn is_higher_than(&self, barriers: f64, beta: f64) -> bool {
        match self {
            Self::Bent { square, along, .. } => {
                along * square / 8.0 >= barriers * along.sqrt().max(1.0 / beta)
            }
            Self::Straight { .. } => false,
        }
    }

    /// Logarithm of the factor of [`Self::correction`], zero where nothing has to change and NaN
    /// where it has no value. It says nothing about the error, and [`NearLine::new`] does.
    pub fn ln_factor(&self, partner: Option<&Self>, beta: f64) -> f64 {
        match self.correction(partner, beta) {
            Ok(found) => found.map_or(0.0, |found| found.ln_factor),
            Err(_) => f64::NAN,
        }
    }

    /// The factor of the reactant in a rate that has no harmonic bend at the crossing. `None`
    /// where the turn and the harmonic bend are enough.
    pub(super) fn alone(
        &self,
        crossing: Option<&Self>,
        beta: f64,
    ) -> Result<Option<AlmostStraight>, SiError> {
        if self.is_higher_than(HIGH, beta) {
            return Ok(None);
        }
        Ok(self.correction(crossing, beta)?.map(AlmostStraight::from))
    }

    /// Refuses a factor that is too uncertain at the reactant (0) or the crossing (1).
    fn require(&self, place: usize, found: &Correction) -> Result<(), SiError> {
        let place = ["minimum of the reactant", "crossing point"][place];
        require_known(found.open, || self.unknown(place))?;
        require_narrow(found.wide, place)
    }

    /// What the second derivatives do not tell, where a rate has no number for it.
    fn unknown(&self, place: &str) -> String {
        match self {
            Self::Bent { square, .. } => format!(
                "the {place} is {:.1e} bohr amu^(1/2) off a straight line, and its second \
                 derivatives do not tell whether it is straight or bent",
                (square / crate::AMU).sqrt()
            ),
            Self::Straight { softest, .. } => format!(
                "the {place} is straight with a bend of only {:.0} cm^-1. The second derivatives \
                 do not show how far such a bend goes, and the bend of the other structure says \
                 that it matters",
                softest.sqrt() / INVERSE_CM
            ),
        }
    }

    /// What the rate has here in place of the harmonic vibrations and the rigid rotation.
    /// `partner` is the other structure of the rate. `None` where nothing has to change.
    fn correction(&self, partner: Option<&Self>, beta: f64) -> Result<Option<Correction>, SiError> {
        match self {
            Self::Straight {
                softest,
                inertia,
                seam,
            } => {
                let Some(quartic) = partner.and_then(Self::quartic) else {
                    return Ok(None);
                };
                let pair = PairOfBends {
                    softest: *softest,
                    inertia: *inertia,
                    seam: *seam,
                };
                pair.correction(quartic, beta).map(Some)
            }
            Self::Bent {
                square,
                along,
                across,
                inertia,
                ..
            } => {
                let quantum = along.sqrt();
                let harmonic = log_turn(*square, beta)
                    - (0.5 * beta * quantum
                        + rgsafemath_core::ln1p_certified(-rgsafemath_core::exp_certified(
                            -beta * quantum,
                        )));
                let quartic = self.quartic().unwrap_or(0.0);
                // Without a quartic term the two curvatures are one, and the smaller one is
                // that of the forces.
                let curvature = if quartic > 0.0 {
                    0.5 * (3.0 * across - along)
                } else {
                    *along
                };
                let form = Form {
                    curvature,
                    quartic,
                    rest: *square,
                };
                let few_quanta = along * square / 8.0 < FEW_QUANTA * quantum;
                let ln_factor = if few_quanta || beta * quantum < CLASSICAL {
                    form.log_partition(quantum, beta)? - harmonic
                } else {
                    form.factor_far_from_line(*along, beta)?
                };
                let open = if self.is_bent() {
                    FORM_ERROR * ln_factor.abs()
                } else {
                    let bare = Form {
                        curvature: *along,
                        quartic: 0.0,
                        rest: *square,
                    };
                    let pair = [along, across].map(|curvature| curvature.max(0.0));
                    (bare.log_partition(quantum, beta)? - harmonic - ln_factor).abs()
                        + log_change_of_pair(pair, beta)
                };
                let colder = classical_beta(quantum, beta);
                Ok(Some(Correction {
                    barrier: -form.energy(*square),
                    ln_factor,
                    open,
                    wide: width(curvature, quartic, *square, colder) / inertia,
                }))
            }
        }
    }
}

/// How a number that has a [`BendPlane`] changes with what the plane has from second derivatives,
/// in first order. The number itself can take long, and noise asks for many small changes.
pub(super) struct BendSlopes {
    /// Of [`BendPlane::curvatures`].
    at: Vec<f64>,
    slopes: Vec<f64>,
}

impl BendSlopes {
    /// Of the number that `of` takes from `plane`. A place without a plane changes nothing.
    pub fn new(
        plane: Option<&BendPlane>,
        of: impl Fn(&BendPlane) -> Result<f64, SiError>,
    ) -> Result<Self, SiError> {
        let Some(plane) = plane else {
            return Ok(Self {
                at: Vec::new(),
                slopes: Vec::new(),
            });
        };
        let at = plane.curvatures();
        let exact = of(plane)?;
        let slope = |(k, step): (usize, f64)| Ok((of(&plane.changed(k, step))? - exact) / step);
        let slopes = plane.steps().into_iter().enumerate().map(slope);
        Ok(Self {
            slopes: slopes.collect::<Result<_, SiError>>()?,
            at,
        })
    }

    /// Change of the number from the plane of [`Self::new`] to this one at the same structure.
    pub fn change(&self, plane: Option<&BendPlane>) -> Result<f64, SiError> {
        if self.at.is_empty() {
            return Ok(0.0);
        }
        let Some(plane) = plane else {
            return Err(SiError::value("the noise leaves no stable bend"));
        };
        let changes = plane.curvatures().into_iter().zip(&self.at);
        let parts = changes.zip(&self.slopes);
        Ok(parts
            .map(|((now, before), slope)| slope * (now - before))
            .sum())
    }
}

/// The bends of a straight molecule, when the other structure of the rate is bent.
struct PairOfBends {
    softest: f64,
    inertia: f64,
    seam: Option<Seam>,
}

impl PairOfBends {
    /// `other` is the quartic term of the bent structure.
    fn correction(&self, other: f64, beta: f64) -> Result<Correction, SiError> {
        let Self {
            softest, inertia, ..
        } = *self;
        let bare = self.log_partition(0.0, beta)?;
        let factor = |quartic: f64| Ok::<_, SiError>(self.log_partition(quartic, beta)? - bare);
        let (quartic, ln_factor, open) = match self.seam {
            Some(seam) if seam.quartic >= 0.0 => {
                let quartic = seam.quartic + seam.share.max(0.0) * other;
                let found = factor(quartic)?;
                let least = (factor(seam.quartic)? - found).abs();
                let most = (factor(quartic + other)? - found).abs();
                (quartic, found, least.max(most) + SEAM_ERROR * found.abs())
            }
            Some(seam) => {
                let size = seam.quartic.abs() + other;
                (0.0, 0.0, factor(size)?.abs())
            }
            None => (0.0, 0.0, factor(other)?.abs()),
        };
        let colder = classical_beta(softest.sqrt(), beta);
        Ok(Correction {
            barrier: 0.0,
            ln_factor,
            open,
            wide: width(softest, quartic, 0.0, colder) / inertia,
        })
    }

    fn log_partition(&self, quartic: f64, beta: f64) -> Result<f64, SiError> {
        let form = Form {
            curvature: self.softest,
            quartic,
            rest: 0.0,
        };
        // The quantum of the harmonic bend with the same width.
        let mut quantum = self.softest.sqrt();
        for _ in 0..4 {
            let (mean, _) = moments(self.softest, quartic, classical_beta(quantum, beta));
            quantum = (self.softest + 8.0 * quartic * mean).sqrt();
        }
        form.log_partition(quantum, beta)
    }
}

/// Logarithm of the partition function of a pair of bends with the curvature `softest` and the
/// energy `quartic r^4`, over the one without this energy. Infinite where it has no value.
pub(super) fn log_ratio_by_fourth_order(softest: f64, quartic: f64, beta: f64) -> f64 {
    let pair = PairOfBends {
        softest,
        inertia: f64::INFINITY,
        seam: None,
    };
    let [with, without] = [quartic, 0.0].map(|quartic| pair.log_partition(quartic, beta));
    match (with, without) {
        (Ok(with), Ok(without)) if (with - without).is_finite() => with - without,
        _ => f64::INFINITY,
    }
}

fn require_narrow(wide: f64, place: &str) -> Result<(), SiError> {
    if wide <= LARGEST_OPEN {
        return Ok(());
    }
    Err(SiError::value(format!(
        "the bend of the {place} is so wide at this temperature that the molecule is neither \
         straight nor bent: its large moments of inertia change by {:.0} %",
        100.0 * wide
    )))
}

fn require_known(open: f64, what: impl FnOnce() -> String) -> Result<(), SiError> {
    if open <= LARGEST_OPEN {
        return Ok(());
    }
    Err(SiError::value(format!(
        "{}. This leaves ln k open by {open:.1}, and at most {LARGEST_OPEN} is accepted",
        what()
    )))
}

pub(super) fn axis_of(x: &[f64]) -> Result<[f64; 3], SiError> {
    let count = (x.len() / 3) as f64;
    let centre = [0, 1, 2].map(|k| {
        let sum: f64 = x.iter().skip(k).step_by(3).sum();
        sum / count
    });
    let farthest = x
        .chunks_exact(3)
        .map(|atom| [0, 1, 2].map(|k| atom[k] - centre[k]))
        .max_by(|a, b| exact_dot_f64(a, a).total_cmp(&exact_dot_f64(b, b)))
        .ok_or_else(|| SiError::value("a molecule has atoms"))?;
    let length = exact_dot_f64(&farthest, &farthest).sqrt();
    Ok(farthest.map(|part| part / length))
}

/// The softest vibration of a straight molecule that moves the atoms off its line: its curvature
/// and its step.
fn pair_of_bends(
    vibrations: impl Iterator<Item = (f64, Vec<f64>)>,
    split: &RigidSplit,
    axis: &[f64; 3],
) -> Option<(f64, Vec<f64>)> {
    vibrations
        .map(|(curvature, mode)| {
            let rows = split.internal.rows().into_iter();
            let step = rows.map(|row| exact_dot_f64(&row.to_vec(), &mode));
            (curvature, step.collect::<Vec<f64>>())
        })
        .filter(|(_, step)| {
            let on_line: f64 = (step.chunks_exact(3))
                .map(|atom| exact_dot_f64(atom, axis).powi(2))
                .sum();
            on_line < 0.5
        })
        .find(|(curvature, _)| *curvature > 0.0)
}

/// The inverse temperature of a classical oscillator with the width of the quantum one.
fn classical_beta(quantum: f64, beta: f64) -> f64 {
    2.0 / quantum * rgsafemath_core::tanh_certified(0.5 * beta * quantum)
}

/// `ln int exp(-beta (c r^2 / 2 + a r^4)) d^2r`.
fn ln_plane(curvature: f64, quartic: f64, beta: f64) -> Result<f64, SiError> {
    if quartic > 0.0 {
        ln_radial_quartic(beta * curvature, 4.0 * beta * quartic, 1.0)
    } else {
        Ok(ln_certified(2.0 * PI / (beta * curvature)))
    }
}

/// Mean and variance of `r^2` in the classical plane.
fn moments(curvature: f64, quartic: f64, beta: f64) -> (f64, f64) {
    let harmonic = || {
        let mean = 2.0 / (beta * curvature);
        (mean, mean * mean)
    };
    if !(quartic > 0.0) {
        return harmonic();
    }
    // A Gaussian in `r^2` that ends at zero.
    let (centre, spread) = (
        -curvature / (4.0 * quartic),
        (2.0 * beta * quartic).sqrt().recip(),
    );
    let place = centre / spread;
    if place < -20.0 {
        return harmonic();
    }
    let edge = if place > 30.0 {
        0.0
    } else {
        (2.0 / PI).sqrt() / erfcx(-place / 2.0_f64.sqrt())
    };
    let variance = spread * spread * (1.0 - place * edge - edge * edge);
    (centre + spread * edge, variance.max(0.0))
}

/// Root of the mean square of the distance of `r^2` from `rest`.
fn width(curvature: f64, quartic: f64, rest: f64, beta: f64) -> f64 {
    let (mean, variance) = moments(curvature, quartic, beta);
    (variance + (mean - rest).powi(2)).sqrt()
}

/// `c r^2 / 2 + a r^4` for the mass 1, with the energy counted from `r^2 = rest`.
struct Form {
    curvature: f64,
    quartic: f64,
    rest: f64,
}

impl Form {
    fn energy(&self, square: f64) -> f64 {
        (0.5 * self.curvature + self.quartic * square) * square
    }

    /// Logarithm of the partition function over that of the turn at `rest` and a harmonic bend
    /// with the curvature `along`, up to the first order in `1 / rest`. Second order in the cubic
    /// term and in the change of the moment of inertia, and first order in the quartic term and
    /// in the angular momentum of zero, have the sum
    ///
    /// ```text
    /// 3 beta / (8 r0^2) (coth x - 1 / x)^2,   x = beta w / 2.
    /// ```
    ///
    /// In the cold it is `-beta` times the shift of the lowest level.
    fn factor_far_from_line(&self, along: f64, beta: f64) -> Result<f64, SiError> {
        let quantum = along.sqrt();
        let colder = classical_beta(quantum, beta);
        let bent = 0.5 * ln_certified(8.0 * PI.powi(3) * self.rest / (colder * along));
        let classical = ln_plane(self.curvature, self.quartic, colder)?
            + colder * self.energy(self.rest)
            - bent;
        let x = 0.5 * beta * quantum;
        let part = 1.0 / rgsafemath_core::tanh_certified(x) - 1.0 / x;
        Ok(classical + 3.0 * beta / (8.0 * self.rest) * part * part)
    }

    /// Logarithm of the partition function of a particle in the plane.
    fn log_partition(&self, quantum: f64, beta: f64) -> Result<f64, SiError> {
        let shift = beta * self.energy(self.rest);
        if beta * quantum < CLASSICAL {
            let (mean, _) = moments(self.curvature, self.quartic, beta);
            let laplacian = 2.0 * self.curvature + 16.0 * self.quartic * mean;
            return Ok(ln_plane(self.curvature, self.quartic, beta)?
                - ln_certified(2.0 * PI * beta)
                - beta * beta * laplacian / 24.0
                + shift);
        }
        let mut last = f64::INFINITY;
        let mut size = 30;
        while size <= LARGEST_BASIS {
            let log = self.sum_of_levels(size, quantum, beta)?;
            if (log - last).abs() < CONVERGED {
                return Ok(log + shift);
            }
            last = log;
            size *= 2;
        }
        Err(SiError::runtime(
            "the levels of the bend do not converge with the size of the basis",
        ))
    }

    /// The levels in the basis of a harmonic oscillator in the plane, for every momentum about
    /// the axis.
    fn sum_of_levels(&self, size: usize, quantum: f64, beta: f64) -> Result<f64, SiError> {
        let mut logs: Vec<f64> = Vec::new();
        for momentum in 0.. {
            let l = momentum as f64;
            // `r^2` in the basis, with one more state for its square.
            let n = size + 1;
            let mut square = Array2::<f64>::zeros((n, n));
            for k in 0..n {
                let own = k as f64;
                square[(k, k)] = (2.0 * own + l + 1.0) / quantum;
                if k + 1 < n {
                    let next = -((own + 1.0) * (own + l + 1.0)).sqrt() / quantum;
                    square[(k, k + 1)] = next;
                    square[(k + 1, k)] = next;
                }
            }
            let mut matrix = vec![0.0; size * size];
            for i in 0..size {
                for j in i.saturating_sub(2)..(i + 3).min(size) {
                    let near = i.min(j).saturating_sub(1)..(i.max(j) + 2).min(n);
                    let fourth: f64 = near.map(|k| square[(i, k)] * square[(k, j)]).sum();
                    let mut value = 0.5 * (self.curvature - quantum * quantum) * square[(i, j)]
                        + self.quartic * fourth;
                    if i == j {
                        value += quantum * (2.0 * i as f64 + l + 1.0);
                    }
                    matrix[i * size + j] = value;
                }
            }
            let levels = linalg::eigvalsh_values(&matrix, size)?;
            let terms: Vec<f64> = (levels.iter())
                .map(|level| exp_certified(-beta * (level - levels[0])))
                .collect();
            let both = if momentum == 0 { 0.0 } else { LN_2 };
            let log = both + ln_certified(exact_sum_f64(&terms)) - beta * levels[0];
            let most = logs.iter().copied().fold(log, f64::max);
            let falls = logs.last().is_some_and(|before| log < *before);
            logs.push(log);
            if falls && log - most < rgsafemath_core::ln_certified(LAST) {
                let shares: Vec<f64> = logs.iter().map(|log| exp_certified(log - most)).collect();
                return Ok(most + ln_certified(exact_sum_f64(&shares)));
            }
        }
        unreachable!("the levels rise with the momentum")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LARGE: f64 = 1e9;

    /// A bent molecule with the quantum `w` and the barrier `barrier` at the line.
    fn bent(w: f64, barrier: f64) -> BendPlane {
        BendPlane::Bent {
            square: 8.0 * barrier / (w * w),
            along: w * w,
            across: 0.0,
            inertia: LARGE,
            states: None,
        }
    }

    fn factor(plane: &BendPlane, beta: f64) -> f64 {
        plane.ln_factor(None, beta)
    }

    fn of_rate(planes: [Option<&BendPlane>; 2]) -> Result<NearLine, SiError> {
        NearLine::new(planes, needed(planes, 1.0), [1.0; 2], false)
    }

    /// Why a rate with this crossing and `reactant` has no number.
    fn refusal(reactant: Option<&BendPlane>, crossing: &BendPlane) -> String {
        let found = of_rate([reactant, Some(crossing)]);
        found.unwrap_err().to_string()
    }

    #[test]
    fn a_classical_bend_has_the_factor_of_the_error_function() {
        for z in [0.01, 0.15, 1.0, 4.9] {
            let expected = (0.5 * (1.0 + libm::erf(f64::sqrt(z)))).ln();
            let found = factor(&bent(1e-3, z), 1.0);
            assert!((found - expected).abs() < 1e-6, "{z}: {found} {expected}");
        }
    }

    /// The path of a cold rate stays at the reactant, and the zero-point levels cancel. So the
    /// one structure far from its line has its small factor too.
    #[test]
    fn both_structures_have_a_factor_or_neither_has() {
        let of = |barriers: [f64; 2]| {
            let [reactant, crossing] = barriers.map(|barrier| bent(1.0, barrier));
            of_rate([Some(&reactant), Some(&crossing)]).unwrap()
        };
        for barriers in [[2.6, 6.0], [6.0, 2.6], [2.6, 40.0]] {
            let found = of(barriers);
            let [reactant, crossing] = [found.reactant, found.crossing].map(Option::unwrap);
            let expected = barriers.map(|barrier| factor(&bent(1.0, barrier), 1.0));
            assert_eq!([reactant.ln_factor, crossing.ln_factor], expected);
            assert_eq!(found.ln_factor(), expected[1] - expected[0]);
        }
        assert!(of([3.1, 40.0]).is_empty());
        // A soft bend in the heat has the whole factor of the error function.
        let [reactant, crossing] = [0.2, 8.0].map(|z| bent(0.2, z));
        let soft = of_rate([Some(&reactant), Some(&crossing)]).unwrap();
        let expected = -(0.5 * (1.0 + libm::erf(f64::sqrt(0.2)))).ln();
        assert!((soft.ln_factor() - expected).abs() < 0.01);
    }

    /// The other structure has no value for its factor, so the size of this one is open.
    #[test]
    fn one_known_factor_is_an_error() {
        let near = bent(1.0, 2.6);
        let size = factor(&near, 1.0).abs();
        for planes in [[Some(&near), None], [None, Some(&near)]] {
            assert!(!needed(planes, 1.0));
            let found = of_rate(planes).unwrap();
            assert!(found.is_empty());
            assert_eq!((found.ln_factor(), found.ln_error()), (0.0, size));
            assert!(found.warning(&[]).contains("one of them only"));
        }
        let far = of_rate([Some(&bent(1.0, 5.1)), None]).unwrap();
        assert_eq!(far.ln_error(), 0.0);
    }

    /// The integral over the bend of a straight crossing takes the place of its factor, and the
    /// one of the reactant stays.
    #[test]
    fn an_integral_over_the_crossing_leaves_the_factor_of_the_reactant() {
        let near = bent(1.0, 2.6);
        let soft = BendPlane::Straight {
            softest: 1e-3,
            inertia: LARGE,
            seam: None,
        };
        for crossing in [None, Some(&soft)] {
            let planes = [Some(&near), crossing];
            let found = NearLine::new(planes, needed(planes, 1.0), [1.0; 2], true).unwrap();
            assert_eq!(found.reactant.unwrap().ln_factor, factor(&near, 1.0));
            assert!(found.crossing.is_none() && found.ln_error() > 0.0);
        }
    }

    /// The first order in `1 / r0^2` and the levels meet where one takes over from the other, so a
    /// rate has no step there, whichever of its structures it is.
    #[test]
    fn the_levels_join_the_first_order_far_from_the_line() {
        let near = bent(1.0, 2.6);
        for beta in [0.6, 2.0, 10.0, 40.0] {
            let sides = [0.9999, 1.0001].map(|part| bent(1.0, part * FEW_QUANTA));
            let [levels, order] = sides.each_ref().map(|plane| factor(plane, beta));
            let allowed = 0.03 * levels.abs() + 3e-5;
            assert!((order - levels).abs() < allowed, "{beta}: {levels} {order}");
            for place in 0..2 {
                let [below, above] = sides.each_ref().map(|far| {
                    let mut planes = [Some(&near); 2];
                    planes[place] = Some(far);
                    let needed = needed(planes, beta);
                    let rate = NearLine::new(planes, needed, [beta; 2], false).unwrap();
                    assert!(rate.reactant.is_some() && rate.crossing.is_some());
                    rate.ln_factor()
                });
                assert!((above - below).abs() < allowed, "{beta}: {below} {above}");
            }
        }
    }

    /// The first quantum correction and the levels meet where one takes over from the other.
    #[test]
    fn the_levels_join_the_classical_integral() {
        for z in [0.05, 0.3, 1.0, 3.0] {
            let [below, above] = [0.999, 1.001].map(|part| factor(&bent(part * CLASSICAL, z), 1.0));
            assert!((below - above).abs() < 1e-3, "{z}: {below} {above}");
        }
    }

    /// Only equal curvatures belong to a straight molecule. One that is bent has none for the turn
    /// about its axis, however shallow it is and however close to its line.
    #[test]
    fn a_bent_molecule_is_never_a_straight_one_off_its_line() {
        for barrier in [10.0, 1.0, 1e-3, 1e-9] {
            for w in [1e-4, 1.0] {
                assert!(bent(w, barrier).off_line().is_none(), "{w} {barrier}");
            }
        }
        // The energy `c r^2 / 2 + a r^4` anywhere on its rise and with its lowest point off the
        // line, where `k = c + 12 a r^2` and `t = c + 4 a r^2`.
        for square in [0.2501, 0.26, 0.3, 1.0, 1e3, 1e6] {
            let (c, a) = (-1.0, 1.0);
            let plane = BendPlane::Bent {
                square,
                along: c + 12.0 * a * square,
                across: c + 4.0 * a * square,
                inertia: LARGE,
                states: None,
            };
            assert!(plane.off_line().is_none(), "{square}");
        }
        let straight = |across: f64| BendPlane::Bent {
            square: 1e-4,
            along: 1.0,
            across,
            inertia: LARGE,
            states: None,
        };
        let pair = straight(0.975).off_line().unwrap();
        assert_eq!(pair.curvatures, [1.0, 0.975]);
        assert!((pair.fourth_order - 0.025 / 8e-4).abs() < 1e-9);
        assert!(straight(0.965).off_line().is_none());
    }

    /// Between a straight and a bent molecule the crossing has the part of its bend along the
    /// path in the error. A bent one has not.
    #[test]
    fn only_a_crossing_that_can_be_straight_has_an_error_along_the_path() {
        let of = |across: f64| BendPlane::Bent {
            square: 0.3,
            along: 1.0,
            across,
            inertia: LARGE,
            states: Some([1.5, 0.5]),
        };
        let rate = |crossing: &BendPlane| {
            let planes = [Some(crossing); 2];
            let plain = NearLine::new(planes, true, [20.0; 2], false).unwrap();
            let along = plain.along_path(planes[1], [17.5, 2.5]);
            (plain.ln_error(), along.ln_error())
        };
        let (plain, along) = rate(&of(0.0));
        assert_eq!(plain, along);
        let (plain, along) = rate(&of(0.985));
        assert!(along - plain > 1.0, "{plain} {along}");
    }

    /// A rate at one energy has the factor at all temperatures, also far above the line and in
    /// the cold, and its parts join without a step.
    #[test]
    fn the_factor_has_no_step_in_the_temperature() {
        for barrier in [2.0, 12.1] {
            let plane = bent(1.0, barrier);
            let factor = |beta: f64| plane.ln_factor(None, beta);
            let mut last = factor(0.05);
            for k in 1..30 {
                let beta = 0.05 * 1.17_f64.powi(k);
                let [next, after] = [beta, beta * 1.0001].map(factor);
                assert!(
                    (next - last).abs() < 0.12,
                    "{barrier} {beta}: {last} {next}"
                );
                assert!(
                    (next - after).abs() < 1e-3,
                    "{barrier} {beta}: {next} {after}"
                );
                last = next;
            }
            let [below, above] = [0.99999, 1.00001].map(|part| factor(part * CLASSICAL));
            assert!((below - above).abs() < 2e-4, "{barrier}: {below} {above}");
        }
    }

    /// Far from the line the levels are those of a turn and of a bend, up to the next order.
    #[test]
    fn a_high_barrier_leaves_the_turn_and_the_bend() {
        for beta in [1.0, 4.0] {
            let found = factor(&bent(1.0, 4.9 * f64::max(1.0, 1.0 / beta)), beta);
            assert!(found.abs() < 0.03 * beta, "{beta}: {found}");
        }
    }

    #[test]
    fn there_is_no_number_between_straight_and_bent() {
        let undecided = BendPlane::Bent {
            square: 1e-4,
            along: 1.0,
            across: 0.9,
            inertia: LARGE,
            states: None,
        };
        let refused = refusal(None, &undecided);
        assert!(refused.contains("straight or bent"), "{refused}");
        let soft = BendPlane::Straight {
            softest: 1e-3,
            inertia: LARGE,
            seam: None,
        };
        let partner = bent(1.0, 1.0);
        let refused = refusal(Some(&partner), &soft);
        assert!(refused.contains("how far such a bend goes"), "{refused}");
        let two_straight = of_rate([Some(&soft); 2]).unwrap();
        assert!(two_straight.is_empty());
        let wide = BendPlane::Straight {
            softest: 1.0,
            inertia: 1.0,
            seam: None,
        };
        let stiff = bent(1.0, 1e3);
        let refused = refusal(Some(&stiff), &wide);
        assert!(refused.contains("neither straight nor bent"), "{refused}");
    }

    #[test]
    fn the_turn_is_a_part_of_the_bend_below_one_quantum() {
        assert!(bent(1.0, 0.9).turns_in_its_bend());
        assert!(!bent(1.0, 1.1).turns_in_its_bend());
        let open = BendPlane::Bent {
            square: 1e3,
            along: 1.0,
            across: 1.0,
            inertia: LARGE,
            states: None,
        };
        assert!(open.turns_in_its_bend());
    }

    /// The factors of two bent structures and their errors cancel, and far from the line there
    /// are none.
    #[test]
    fn two_bent_structures_have_the_difference_of_their_errors() {
        let of = |barrier: f64| match bent(0.5, barrier) {
            BendPlane::Bent {
                square,
                along,
                across,
                states,
                ..
            } => BendPlane::Bent {
                square,
                along,
                across,
                inertia: 1.5 * square,
                states,
            },
            straight => straight,
        };
        let rate = |barriers: [f64; 2]| {
            let [reactant, crossing] = barriers.map(of);
            of_rate([Some(&reactant), Some(&crossing)]).unwrap()
        };
        let same = rate([1.0, 1.0]);
        assert!(same.reactant.unwrap().ln_error > 0.3);
        assert_eq!((same.ln_factor(), same.ln_error()), (0.0, 0.0));
        let close = rate([1.0, 1.1]);
        assert!(close.ln_error() > 0.0 && close.ln_error() < 0.1);
        assert!(rate([3.1, 4.0]).is_empty());
        assert!(rate([2.9, 4.0]).reactant.is_some());
    }

    /// Both curvatures of a molecule of three atoms from its Cartesian Hessian.
    #[test]
    fn the_curvatures_come_from_the_cartesian_hessian() {
        let masses: Vec<f64> = [2.0, 12.0, 16.0].iter().flat_map(|m| [*m; 3]).collect();
        let energy = |x: &[f64]| {
            let side = |k: usize| [0, 1, 2].map(|i| x[3 * k + i] - x[3 + i]);
            let (a, b) = (side(0), side(2));
            let [la, lb] = [&a, &b].map(|v| exact_dot_f64(v, v).sqrt());
            let cos = exact_dot_f64(&a, &b) / (la * lb);
            0.5 * ((la - 2.0).powi(2) + (lb - 2.2).powi(2)) + 0.05 * (cos + 0.9).powi(2)
        };
        let angle = f64::acos(-0.9);
        let x = [
            2.0 * angle.sin(),
            0.0,
            2.0 * angle.cos(),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            2.2,
        ];
        let h = 1e-3;
        let mut hessian = Array2::zeros((9, 9));
        for ((i, j), value) in hessian.indexed_iter_mut() {
            let at = |si: f64, sj: f64| {
                let mut y = x;
                y[i] += si * h;
                y[j] += sj * h;
                energy(&y)
            };
            let second = at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0);
            *value = second / (4.0 * h * h * f64::sqrt(masses[i] * masses[j]));
        }
        let split = RigidSplit::new(&x, &masses, true).unwrap();
        let plane = BendPlane::new(&x, &masses, &split, &hessian, None).unwrap();
        let Some(BendPlane::Bent {
            square,
            along,
            across,
            ..
        }) = plane
        else {
            panic!("{plane:?}");
        };
        assert!((across / along).abs() < 1e-4, "{across} {along}");
        // The barrier is 0.05 * 0.1^2, and the next order of the cosine changes it by a few percent.
        let barrier = along * square / 8.0;
        assert!((barrier / 5e-4 - 1.0).abs() < 0.1, "{barrier}");
    }

    /// The product of a held crossing falls along the difference of its two bonds. Between two
    /// equal atoms this is no part of the bend.
    #[test]
    fn a_falling_vibration_without_a_part_in_the_bend_leaves_the_plane() {
        let masses: Vec<f64> = [1.0, 12.0, 1.0].iter().flat_map(|m| [*m; 3]).collect();
        let angle = f64::acos(-0.9);
        let x = [
            2.0 * angle.sin(),
            0.0,
            2.0 * angle.cos(),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            2.0,
        ];
        let split = RigidSplit::new(&x, &masses, true).unwrap();
        let plane = |difference: f64, mixed: f64| {
            let energy = |x: &[f64]| {
                let side = |k: usize| [0, 1, 2].map(|i| x[3 * k + i] - x[3 + i]);
                let (a, b) = (side(0), side(2));
                let [la, lb] = [&a, &b].map(|v| exact_dot_f64(v, v).sqrt());
                let cos = exact_dot_f64(&a, &b) / (la * lb) + 0.9;
                let apart = la - lb;
                0.5 * (la + lb - 4.0).powi(2)
                    + 0.05 * cos * cos
                    + apart * (0.5 * difference * apart + mixed * cos)
            };
            let h = 1e-3;
            let hessian = Array2::from_shape_fn((9, 9), |(i, j)| {
                let at = |si: f64, sj: f64| {
                    let mut y = x;
                    y[i] += si * h;
                    y[j] += sj * h;
                    energy(&y)
                };
                let second = at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0);
                second / (4.0 * h * h * f64::sqrt(masses[i] * masses[j]))
            });
            BendPlane::new(&x, &masses, &split, &hessian, None).unwrap()
        };
        let along = |plane: Option<BendPlane>| match plane {
            Some(BendPlane::Bent { along, .. }) => along,
            other => panic!("{other:?}"),
        };
        let [held, falling] = [0.5, -0.3].map(|difference| along(plane(difference, 0.0)));
        // The finite differences leave 9e-6, and a quarter of it with half of the step.
        assert!((falling / held - 1.0).abs() < 2e-5, "{falling} {held}");
        // A flat vibration with a small part in the bend can have much of its softness.
        assert!(plane(-1e-4, 3e-3).is_none());
        assert!(plane(-1e-4, 1e-4).is_some());
    }

    /// Two springs along the line and a bend, all in the curvilinear lengths of the molecule. The
    /// lowest point of the crossing at every angle is known in closed form.
    #[test]
    fn the_fourth_order_of_a_straight_crossing_comes_from_both_states() {
        let masses: Vec<f64> = [2.0, 12.0, 16.0].iter().flat_map(|m| [*m; 3]).collect();
        // The force of each bond and the curvature of the bend, which is `k (1 + cos)`.
        let (force, bend) = ([[0.03, -0.01], [-0.045, 0.015]], [-0.02, 0.06]);
        let spring = [0.4, 0.5];
        let lengths = [2.0, 2.2];
        let energy = |state: usize, x: &[f64]| {
            let side = |k: usize| [0, 1, 2].map(|i| x[3 * k + i] - x[3 + i]);
            let (a, b) = (side(0), side(2));
            let [la, lb] = [&a, &b].map(|v| exact_dot_f64(v, v).sqrt());
            let cos = exact_dot_f64(&a, &b) / (la * lb);
            let far = [la - lengths[0], lb - lengths[1]];
            let bonds: f64 = (0..2)
                .map(|k| far[k] * (force[state][k] + 0.5 * spring[k] * far[k]))
                .sum();
            bonds + bend[state] * (1.0 + cos)
        };
        let x = [0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.2];
        let step = |i: usize, j: usize, h: f64, state: usize| {
            let at = |si: f64, sj: f64| {
                let mut y = x;
                y[i] += si * h;
                y[j] += sj * h;
                energy(state, &y)
            };
            (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / (4.0 * h * h)
        };
        let hessians = [0, 1].map(|state| {
            Array2::from_shape_fn((9, 9), |(i, j)| {
                step(i, j, 1e-3, state) / f64::sqrt(masses[i] * masses[j])
            })
        });
        let along_line = [-1.0, 0.0, 1.0];
        let difference = [0, 1].map(|k| force[0][k] - force[1][k]);
        let normal: Vec<f64> = (0..9)
            .map(|i| match i {
                2 => along_line[0] * difference[0],
                5 => difference[0] - difference[1],
                8 => along_line[2] * difference[1],
                _ => 0.0,
            })
            .zip(&masses)
            .map(|(slope, mass)| slope / mass.sqrt())
            .collect();
        let share = 0.6;
        let seam = &hessians[0] * share + &hessians[1] * (1.0 - share);
        let states = States {
            hessians: hessians.each_ref(),
            normal: &normal,
            share,
        };
        let split = RigidSplit::new(&x, &masses, true).unwrap();
        let plane = BendPlane::new(&x, &masses, &split, &seam, Some(&states)).unwrap();
        let Some(BendPlane::Straight {
            softest,
            seam: Some(seam),
            ..
        }) = plane
        else {
            panic!("{plane:?}");
        };
        // The moment of inertia for the angle: `k (1 + cos) = k angle^2 / 2` has the curvature `k`.
        let stiffness = share * bend[0] + (1.0 - share) * bend[1];
        let inertia = stiffness / softest;
        let gap = 0.5 * (bend[0] - bend[1]) / inertia;
        let softness: f64 = (0..2).map(|k| difference[k].powi(2) / spring[k]).sum();
        let expected = gap * gap / (2.0 * softness);
        let ratio = seam.quartic / expected;
        assert!((ratio - 1.0).abs() < 1e-3, "{} {expected}", seam.quartic);
    }

    /// The slopes give the change of a factor by a small change of the curvatures, and a plane
    /// that is gone has no change.
    #[test]
    fn slopes_give_the_change_of_a_factor() {
        for plane in [bent(1.0, 2.6), bent(0.2, 0.4)] {
            let slopes = BendSlopes::new(Some(&plane), |plane| Ok(factor(plane, 1.0))).unwrap();
            assert_eq!(slopes.change(Some(&plane)).unwrap(), 0.0);
            let by = 0.01 * plane.curvatures()[0];
            let [less, more] = [-by, by].map(|by| plane.changed(0, by));
            let exact = factor(&more, 1.0) - factor(&less, 1.0);
            let found = slopes.change(Some(&more)).unwrap() - slopes.change(Some(&less)).unwrap();
            assert!((found / exact - 1.0).abs() < 0.02, "{found} {exact}");
            assert!(slopes.change(None).is_err());
        }
        let nothing = BendSlopes::new(None, |_| Ok(1.0)).unwrap();
        assert_eq!(nothing.change(None).unwrap(), 0.0);
    }
}
