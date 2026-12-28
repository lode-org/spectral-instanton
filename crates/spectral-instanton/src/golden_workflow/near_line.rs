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
//! that a file has a little off its line has `t = k`, and the harmonic pair of bends comes out.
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
//! The volume of the turns and the angular factor of the rigid motions are left out in every
//! partition function, because they cancel in a rate. When only one of the two structures is
//! straight, [`log_extra_turn`](crate::nonadiabatic_lobatto::log_extra_turn) has what they leave.

use std::f64::consts::{LN_2, PI};

use ndarray::Array2;
use rgsafemath_core::{exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::Serialize;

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
const SAME: f64 = 0.01;
/// Relative size of the last levels and momenta in the partition function.
const LAST: f64 = 1e-10;
/// Change of the logarithm of the partition function with a larger basis.
const CONVERGED: f64 = 1e-7;
const LARGEST_BASIS: usize = 240;
/// Barrier at the line over the quantum of the bend from which on the classical factor takes the
/// place of the levels, which need a large basis there.
const FEW_QUANTA: f64 = 12.0;

/// What a rate has for one of its structures close to a line.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct AlmostStraight {
    /// Energy of the straight molecule above the structure, in `cm^-1`.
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

/// The two structures of a rate where they are close to a line. Null for one that is not, and
/// for the straight one of two straight structures.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct NearLine {
    pub reactant: Option<AlmostStraight>,
    pub crossing: Option<AlmostStraight>,
    #[serde(skip)]
    error: f64,
}

impl NearLine {
    /// Of the bends at the reactant and in the crossing, each at its inverse temperature, where
    /// they are [`needed`]. An error is the reason why there is no rate. The integral over the bend
    /// of a straight crossing on the surfaces of engines needs none of this for the crossing, so
    /// where it `may_follow` the reason is left out.
    pub(super) fn new(
        planes: [Option<&BendPlane>; 2],
        needed: [bool; 2],
        betas: [f64; 2],
        may_follow: bool,
    ) -> Result<Self, SiError> {
        const PLACES: [&str; 2] = ["minimum of the reactant", "crossing point"];
        let found = |place: usize| match planes[place].filter(|_| needed[place]) {
            Some(own) => own.correction(planes[1 - place], betas[place]),
            None => Ok(None),
        };
        let mut found = [found(0)?, found(1)?];
        // Both bends make the molecule shorter and have the same form, so the errors of two bent
        // structures cancel as their factors do.
        let both_bent = planes
            .iter()
            .all(|plane| plane.is_some_and(BendPlane::is_bent));
        if both_bent {
            let [open, wide] =
                [|own: &Correction| own.open, |own: &Correction| own.wide].map(|of| {
                    (found[0].as_ref().map_or(0.0, of) - found[1].as_ref().map_or(0.0, of)).abs()
                });
            let place = usize::from(found[0].is_none());
            if let Some(plane) = planes[place].filter(|_| found[place].is_some()) {
                require_known(open, || plane.unknown(PLACES[place]))?;
                require_narrow(wide, PLACES[place])?;
            }
            return Ok(Self {
                reactant: found[0].map(AlmostStraight::from),
                crossing: found[1].map(AlmostStraight::from),
                error: open + wide,
            });
        }
        for (place, own) in found.iter_mut().enumerate() {
            let (Some(plane), Some(correction)) = (planes[place], &own) else {
                continue;
            };
            let known = require_known(correction.open, || plane.unknown(PLACES[place]))
                .and_then(|()| require_narrow(correction.wide, PLACES[place]));
            match known {
                Err(_) if place == 1 && plane.is_straight() && may_follow => *own = None,
                known => known?,
            }
        }
        Ok(Self {
            reactant: found[0].map(AlmostStraight::from),
            crossing: found[1].map(AlmostStraight::from),
            error: found.iter().flatten().map(|own| own.open + own.wide).sum(),
        })
    }

    /// The error that belongs to the crossing, and with [`Self::without_crossing`] goes with it.
    pub(super) fn without_crossing(self) -> Self {
        Self {
            crossing: None,
            error: self.reactant.map_or(0.0, |own| own.ln_error),
            ..self
        }
    }

    /// Logarithm of the factor of the rate.
    pub(super) fn ln_factor(&self) -> f64 {
        let of = |place: Option<AlmostStraight>| place.map_or(0.0, |place| place.ln_factor);
        of(self.crossing) - of(self.reactant)
    }

    pub(super) fn ln_error(&self) -> f64 {
        self.error
    }

    /// Logarithm of the factor that the rate has from here in place of the harmonic bend of the
    /// crossing. Who changes the bend in another way asks this, and not when a crossing needs one.
    pub(super) fn ln_factor_of_crossing(&self) -> Option<f64> {
        self.crossing.map(|crossing| crossing.ln_factor)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.reactant.is_none() && self.crossing.is_none()
    }
}

/// Which of the reactant and the crossing need a factor in place of the harmonic bend and the turn
/// at `beta`. A rate at one energy is an integral over temperatures, which has no value for a
/// function with a step, so it takes one answer for all of them.
pub(super) fn needed(planes: [Option<&BendPlane>; 2], beta: f64) -> [bool; 2] {
    let both = |of: &dyn Fn(&BendPlane) -> bool| planes.iter().all(|plane| plane.is_some_and(of));
    if both(&|plane| plane.is_bent() && plane.is_higher_than(BOTH_HIGH, beta)) {
        return [false; 2];
    }
    planes.map(|plane| plane.is_some_and(|plane| !plane.is_higher_than(HIGH, beta)))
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
        seam: Option<Seam>,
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

/// The distances of the atoms from the long axis and the same turned about it by a right angle,
/// in mass-weighted coordinates, with the two smallest moments of inertia.
fn off_axis(x: &[f64], masses: &[f64]) -> Result<([Vec<f64>; 2], [f64; 2]), SiError> {
    let mass: Vec<f64> = masses.iter().step_by(3).copied().collect();
    let total = exact_sum_f64(&mass);
    let centre = [0, 1, 2].map(|k| {
        let values: Vec<f64> = x.iter().skip(k).step_by(3).copied().collect();
        exact_dot_f64(&values, &mass) / total
    });
    let atoms: Vec<[f64; 3]> = (x.chunks_exact(3).zip(&mass))
        .map(|(atom, mass)| [0, 1, 2].map(|k| mass.sqrt() * (atom[k] - centre[k])))
        .collect();
    let mut spread = vec![0.0; 9];
    for atom in &atoms {
        for k in 0..3 {
            for l in 0..3 {
                spread[3 * k + l] += atom[k] * atom[l];
            }
        }
    }
    // The molecule is longest along the last direction, which has the smallest moment.
    let (spreads, axes) = linalg::eigh(&spread, 3)?;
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

/// Logarithm of the partition function of the turn about an axis with this moment of inertia.
pub(super) fn log_turn(moment: f64, beta: f64) -> f64 {
    0.5 * ln_certified(2.0 * PI * moment / beta)
}

impl BendPlane {
    /// Of a structure with the mass-weighted Hessian `hessian` of its state, or of its crossing
    /// of the two `states`. `None` without a bend that is stable.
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
        let shares: Vec<(f64, f64)> = vibrations
            .map(|(curvature, mode)| (curvature, exact_dot_f64(&mode, &outward).powi(2)))
            .collect();
        if shares.iter().any(|(curvature, _)| !(*curvature > 0.0)) {
            return Ok(None);
        }
        let softness = exact_sum_f64(
            &shares
                .iter()
                .map(|(w, share)| share / w)
                .collect::<Vec<_>>(),
        );
        Ok(Some(Self::Bent {
            square,
            along: 1.0 / softness,
            across: along(hessian, &unit(&turn)),
            inertia,
            seam: seam(&away)?,
        }))
    }

    pub fn is_straight(&self) -> bool {
        matches!(self, Self::Straight { .. })
    }

    /// Whether this is a straight molecule a little off its line.
    fn is_off_line(&self) -> bool {
        match self {
            Self::Bent { along, across, .. } => (along - across).abs() <= SAME * along,
            Self::Straight { .. } => false,
        }
    }

    /// The quartic term of a bent molecule.
    fn quartic(&self) -> Option<f64> {
        if self.is_off_line() {
            return None;
        }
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

    /// Whether the lowest level is not in the bent shape: the molecule is straight a little off
    /// its line, or its energy at the line is below the quantum of the bend. The turn about the
    /// axis is a part of the bends then, also for an energy without rotation. This does not
    /// depend on the temperature, so an integral over temperatures has no step from it.
    pub fn turns_in_its_bend(&self) -> bool {
        match self {
            Self::Bent { square, along, .. } => {
                self.is_off_line() || along * square / 8.0 < along.sqrt()
            }
            Self::Straight { .. } => false,
        }
    }

    fn is_bent(&self) -> bool {
        !self.is_straight() && !self.is_off_line()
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

    /// What the second derivatives do not tell, where a rate has no number for it.
    fn unknown(&self, place: &str) -> String {
        match self {
            Self::Bent { square, .. } if self.is_bent() => format!(
                "the {place} is {:.1e} bohr amu^(1/2) off a straight line, and its second \
                 derivatives do not tell whether it is straight or bent",
                (square / crate::AMU).sqrt()
            ),
            Self::Bent { along: softest, .. } | Self::Straight { softest, .. } => format!(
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
                seam,
            } => {
                let quantum = along.sqrt();
                let harmonic = log_turn(*square, beta)
                    - (0.5 * beta * quantum + (-(-beta * quantum).exp()).ln_1p());
                if self.is_off_line() {
                    let pair = PairOfBends {
                        softest: *along,
                        inertia: *inertia,
                        seam: *seam,
                    };
                    let mut found = match partner.and_then(Self::quartic) {
                        Some(quartic) => pair.correction(quartic, beta)?,
                        None => Correction::default(),
                    };
                    let bare = Form {
                        curvature: *along,
                        quartic: 0.0,
                        rest: *square,
                    };
                    found.ln_factor += bare.log_partition(quantum, beta)? - harmonic;
                    return Ok(Some(found));
                }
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
                    form.classical_factor(*along, classical_beta(quantum, beta))?
                };
                let straight = across.abs() > 0.5 * along;
                let open = if straight {
                    let bare = Form {
                        curvature: *along,
                        quartic: 0.0,
                        rest: *square,
                    };
                    (bare.log_partition(quantum, beta)? - harmonic - ln_factor).abs()
                } else {
                    FORM_ERROR * ln_factor.abs()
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
    2.0 / quantum * (0.5 * beta * quantum).tanh()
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
    /// with the curvature `along`, with the first quantum correction. `beta` is the one of a
    /// classical bend with the width of the quantum one.
    fn classical_factor(&self, along: f64, beta: f64) -> Result<f64, SiError> {
        let (mean, _) = moments(self.curvature, self.quartic, beta);
        let laplacian = 2.0 * self.curvature + 16.0 * self.quartic * mean;
        let bent = 0.5 * ln_certified(8.0 * PI.powi(3) * self.rest / (beta * along));
        Ok(
            ln_plane(self.curvature, self.quartic, beta)? + beta * self.energy(self.rest)
                - bent
                - beta * beta * (laplacian - along) / 24.0,
        )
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
            if falls && log - most < LAST.ln() {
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
            seam: None,
        }
    }

    fn factor(plane: &BendPlane, beta: f64) -> f64 {
        match needed([Some(plane), None], beta) {
            [true, _] => plane.ln_factor(None, beta),
            _ => 0.0,
        }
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
        assert_eq!(factor(&bent(1e-3, 5.1), 1.0), 0.0);
    }

    /// The first quantum correction and the levels meet where one takes over from the other.
    #[test]
    fn the_levels_join_the_classical_integral() {
        for z in [0.05, 0.3, 1.0, 3.0] {
            let [below, above] = [0.999, 1.001].map(|part| factor(&bent(part * CLASSICAL, z), 1.0));
            assert!((below - above).abs() < 1e-3, "{z}: {below} {above}");
        }
    }

    /// `r^2 / 2` in the plane has the partition function `1 / (2 sinh(beta / 2))^2`, whatever
    /// place on it the file has.
    #[test]
    fn a_straight_molecule_off_its_line_has_a_pair_of_bends() {
        for beta in [0.1_f64, 1.0, 6.0] {
            let square = 1e-4;
            let plane = BendPlane::Bent {
                square,
                along: 1.0,
                across: 1.0,
                inertia: LARGE,
                seam: None,
            };
            let turn = 0.5 * (2.0 * PI * square / beta).ln() - (2.0 * (0.5 * beta).sinh()).ln();
            let expected = -2.0 * (2.0 * (0.5 * beta).sinh()).ln() + 0.5 * beta * square;
            let found = factor(&plane, beta) + turn;
            assert!(
                (found - expected).abs() < 2e-5,
                "{beta}: {found} {expected}"
            );
        }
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
            seam: None,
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
        let off_line = BendPlane::Bent {
            square: 1e3,
            along: 1.0,
            across: 1.0,
            inertia: LARGE,
            seam: None,
        };
        assert!(off_line.turns_in_its_bend());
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
                seam,
                ..
            } => BendPlane::Bent {
                square,
                along,
                across,
                inertia: 1.5 * square,
                seam,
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
}
