//! What an error of the forces does to `ln κ` that no search for noise sees,
//! because it is steady or changes slowly from one geometry to the next.
//!
//! The thermal motion about the orbit moves the mean geometry by `a`, by the third
//! derivatives of the surface. The error `δ` of the gradient acts along that shift, and at
//! first order
//!
//! `δ ln κ = −β (⟨δ · a⟩ − δ_‡ · a_‡)`
//!
//! with the mean over the period of the orbit and the same at the saddle `‡`.
//!
//! The energy of a self-consistent field that ends early is wrong at second order in what
//! the field lacks, and its gradient at first order. The energy between `x − s a` and
//! `x + s a`, less the work of the gradients there, is therefore `−2 s δ · a`. The shift of the
//! saddle stands for that along the orbit.
//!
//! The part is an estimate and goes into the bar, not into the rate.

use std::f64::consts::PI;

use crate::cold::system_motion;
use crate::energy_fit::no_gradient;
use crate::error::SiError;
use crate::step_error::{saddle_modes, Orbit};
use crate::{ColdSystem, Pes};

/// Factor on the first-order part. The shift is that of the saddle, and the errors of the
/// products are not in it.
const MARGIN: f64 = 1.5;
/// Displacement along a vibration, in units of its thermal amplitude, and the largest one
/// of a coordinate in bohr.
const REACH: f64 = 0.4;
const LARGEST_REACH: f64 = 0.3;
/// Largest displacement of a coordinate in bohr where energy and work are compared.
const STEP: f64 = 0.02;
/// How often the step is halved at most, and the share of the part that is left after a
/// halving where Simpson's rule makes the part. The rule leaves 1/16 on a smooth surface, an
/// error of the forces all.
const HALVINGS: usize = 6;
const OF_THE_RULE: f64 = 0.5;
/// Points of the half period of the orbit.
const POINTS: std::ops::RangeInclusive<usize> = 3..=10;
/// Share of the calls of a row that the comparison may add.
const SHARE: f64 = 0.05;
/// Share of the target below which the part is left out, and the smallest part: Simpson's
/// rule over [`STEP`] leaves up to `1e-6` on a smooth surface.
const SMALLEST_SHARE: f64 = 0.1;
const SMALLEST_PART: f64 = 1e-6;

/// Estimated size of the part, with its margin, and the gradients that it took. Zero where
/// it is too small to count beside `target`.
///
/// `hessian` is the mass-weighted one of the saddle, and `calls` are those of the row.
pub(crate) fn ln_kappa_force_error<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    calls: u64,
    target: f64,
    hessian: &[f64],
) -> (Result<f64, SiError>, u64) {
    // The forces of a fitted surface are the derivatives of its energy.
    if pes.curvature_without_surface_calls() {
        return (Ok(0.0), 0);
    }
    let mut asked = 0;
    let least = SMALLEST_PART.max(SMALLEST_SHARE * target);
    let part = part_of_the_error(pes, system, beta, orbit, calls, hessian, least, &mut asked);
    (
        part.map(|part| if part > least { part } else { 0.0 }),
        asked,
    )
}

#[allow(clippy::too_many_arguments)]
fn part_of_the_error<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    calls: u64,
    hessian: &[f64],
    least: f64,
    asked: &mut u64,
) -> Result<f64, SiError> {
    let masses = system.masses;
    let vibrations: Vec<Vibration> = (saddle_modes(system, system_motion(system)?, hessian)?
        .into_iter())
    .filter(|(square, _)| *square > 0.0)
    .map(|(square, v)| Vibration::new(square, &v, masses, beta))
    .collect();
    if vibrations.is_empty() {
        return Ok(0.0);
    }
    let shift = shift_of_the_mean(pes, system.x_ts, &vibrations, asked)?;
    if !shift.iter().all(|a| a.is_finite()) {
        return Err(not_finite());
    }
    let largest = shift.iter().fold(0.0_f64, |most, a| most.max(a.abs()));
    if !(largest > 0.0) {
        return Ok(0.0);
    }

    let affordable = (SHARE * calls as f64) as usize;
    let points = (affordable.saturating_sub(*asked as usize + 3 + 4) / 3)
        .clamp(*POINTS.start(), *POINTS.end());
    let mut places = vec![system.x_ts.to_vec()];
    for i in 0..points {
        places.push(orbit.at(PI * i as f64 / (points - 1) as f64)?);
    }
    let slopes = slopes_along(&evaluated(pes, &places, asked)?.1, &shift);
    let part = |along: &[f64]| {
        let (saddle, path) = (along[0], &along[1..]);
        let ends = 0.5 * (path[0] + path[points - 1]);
        let mean = (path.iter().sum::<f64>() - ends) / (points - 1) as f64;
        let part = MARGIN * beta * (mean - saddle).abs();
        if part.is_finite() {
            Ok(part)
        } else {
            Err(not_finite())
        }
    };
    let mut share = STEP / largest;
    let mut along = errors_along(pes, &places, &slopes, &shift, share, asked)?;
    // A shift far longer than the step magnifies what Simpson's rule leaves. A shorter step
    // takes that away and keeps an error of the forces. The saddle and the place that differs
    // most from it tell which of the two it is.
    let mut halvings = HALVINGS;
    while part(&along)? > least {
        let from_saddle = |i: usize| (along[i] - along[0]).abs();
        let far = (1..along.len())
            .max_by(|&i, &j| from_saddle(i).total_cmp(&from_saddle(j)))
            .unwrap_or(1);
        let pair = [places[0].clone(), places[far].clone()];
        let slopes_there = [slopes[0], slopes[far]];
        let (mut left, mut shorter) = (from_saddle(far), share);
        while halvings > 0 && MARGIN * beta * left > least {
            halvings -= 1;
            let probe = errors_along(pes, &pair, &slopes_there, &shift, 0.5 * shorter, asked)?;
            let now = (probe[1] - probe[0]).abs();
            if !now.is_finite() {
                return Err(not_finite());
            }
            if now > OF_THE_RULE * left {
                break;
            }
            (left, shorter) = (now, 0.5 * shorter);
        }
        if shorter == share {
            break;
        }
        share = shorter;
        along = errors_along(pes, &places, &slopes, &shift, share, asked)?;
    }
    part(&along)
}

fn not_finite() -> SiError {
    SiError::NonFinite {
        quantity: std::borrow::Cow::Borrowed("part of an error of the forces"),
    }
}

/// A vibration of the saddle.
struct Vibration {
    /// Squared frequency.
    square: f64,
    /// Displacement by one mass-weighted unit, in bohr.
    unit: Vec<f64>,
    /// Thermal amplitude in mass-weighted units.
    amplitude: f64,
}

impl Vibration {
    fn new(square: f64, v: &[f64], masses: &[f64], beta: f64) -> Self {
        let omega = square.sqrt();
        Self {
            square,
            unit: v.iter().zip(masses).map(|(v, m)| v / m.sqrt()).collect(),
            amplitude: (0.5 / (omega * rgsafemath_core::tanh_certified(0.5 * beta * omega))).sqrt(),
        }
    }
}

/// How far the thermal motion of `vibrations` moves the mean geometry at the saddle, in
/// bohr. The third derivatives come from the change of the gradient to both sides.
fn shift_of_the_mean<P: Pes>(
    pes: &mut P,
    saddle: &[f64],
    vibrations: &[Vibration],
    asked: &mut u64,
) -> Result<Vec<f64>, SiError> {
    let d = saddle.len();
    let reach: Vec<f64> = (vibrations.iter())
        .map(|mode| {
            let most = mode.unit.iter().fold(0.0_f64, |most, u| most.max(u.abs()));
            REACH.min(LARGEST_REACH / (mode.amplitude * most))
        })
        .collect();
    let mut places = vec![saddle.to_vec()];
    for (mode, reach) in vibrations.iter().zip(&reach) {
        let step = reach * mode.amplitude;
        places.extend([-step, step].map(|step| moved(saddle, &mode.unit, step)));
    }
    let (_, gradients) = evaluated(pes, &places, asked)?;
    let (middle, sides) = gradients.split_at(d);
    let mut force = vec![0.0; d];
    for (pair, reach) in sides.chunks_exact(2 * d).zip(&reach) {
        for (a, force) in force.iter_mut().enumerate() {
            *force -= 0.5 * (pair[a] + pair[d + a] - 2.0 * middle[a]) / (reach * reach);
        }
    }
    let mut shift = vec![0.0; d];
    for mode in vibrations {
        let pushed = dot(&force, &mode.unit) / mode.square;
        (shift.iter_mut().zip(&mode.unit)).for_each(|(shift, u)| *shift += pushed * u);
    }
    Ok(shift)
}

/// `−δ · shift` at each of `places`, from their `slopes` along the shift, and the energies and
/// gradients at `share` of the shift to both sides.
fn errors_along<P: Pes>(
    pes: &mut P,
    places: &[Vec<f64>],
    slopes: &[f64],
    shift: &[f64],
    share: f64,
    asked: &mut u64,
) -> Result<Vec<f64>, SiError> {
    let sides: Vec<Vec<f64>> = (places.iter())
        .flat_map(|x| [-share, share].map(|by| moved(x, shift, by)))
        .collect();
    let (energies, gradients) = evaluated(pes, &sides, asked)?;
    let beside = slopes_along(&gradients, shift);
    let rows = energies.chunks_exact(2).zip(beside.chunks_exact(2));
    Ok((rows.zip(slopes))
        .map(|((energy, beside), slope)| {
            let work = (beside[0] + 4.0 * slope + beside[1]) / 6.0;
            (energy[1] - energy[0]) / (2.0 * share) - work
        })
        .collect())
}

fn slopes_along(gradients: &[f64], shift: &[f64]) -> Vec<f64> {
    (gradients.chunks_exact(shift.len()))
        .map(|gradient| dot(gradient, shift))
        .collect()
}

fn evaluated<P: Pes>(
    pes: &mut P,
    places: &[Vec<f64>],
    asked: &mut u64,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let d = places.first().map_or(0, Vec::len);
    *asked += places.len() as u64;
    let found = pes.try_evaluate(&places.concat(), places.len(), d, 1)?;
    let gradient = found.gradient.ok_or_else(no_gradient)?;
    if found.energy.len() != places.len() || gradient.len() != places.len() * d {
        return Err(no_gradient());
    }
    Ok((found.energy, gradient))
}

fn moved(x: &[f64], along: &[f64], by: f64) -> Vec<f64> {
    x.iter().zip(along).map(|(x, a)| x + by * a).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cold::found_or_on_the_surface;
    use crate::force_jump::tests::MASSES;
    use crate::orbit_hessians::Missed;
    use crate::{ColdOptions, ColdRate, PesDeriv};

    /// `V = v₀ sech² x + k/2 (1 − e^{−y})² + k/2 z²` for one atom, whose force along `y` has the
    /// error `steady + growing · tanh² x` that its energy and its products have not.
    ///
    /// With `bent` the term in `z` is `(1 + tanh² x)(c w² − 2 c w₀ w)`, `w = 1 − cos z`, which has
    /// its minimum at `z = bent` and the curvature `k` there.
    struct Barrier {
        steady: f64,
        growing: f64,
        bent: f64,
        fitted: bool,
        /// How many places [`ln_kappa_force_error`] can ask for before the force is no
        /// longer finite.
        finite: u64,
        /// The same as a number of all places.
        lost_from: u64,
        places: u64,
    }

    impl Barrier {
        const V0: f64 = 0.02;
        const K: f64 = 0.04;

        fn new(steady: f64, growing: f64) -> Self {
            Self {
                steady,
                growing,
                bent: 0.0,
                fitted: false,
                finite: u64::MAX,
                lost_from: u64::MAX,
                places: 0,
            }
        }

        /// The term in `z` without its factor in `x`, with two derivatives.
        fn bend(&self, z: f64) -> [f64; 3] {
            let w = |z: f64| 2.0 * (0.5 * z).sin().powi(2);
            let c = 0.5 * Self::K / self.bent.sin().powi(2);
            let slope = 2.0 * c * (w(z) - w(self.bent));
            [
                c * w(z) * (w(z) - 2.0 * w(self.bent)),
                slope * z.sin(),
                slope * z.cos() + 2.0 * c * z.sin().powi(2),
            ]
        }
    }

    impl Pes for Barrier {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, deriv: u8) -> PesDeriv {
            let (mut energy, mut gradient) = (Vec::new(), Vec::new());
            for r in xs.chunks_exact(d) {
                self.places += 1;
                let (tanh, y) = (r[0].tanh(), (-r[1]).exp());
                let bell = 1.0 - tanh * tanh;
                energy
                    .push(Self::V0 * bell + 0.5 * Self::K * ((1.0 - y) * (1.0 - y) + r[2] * r[2]));
                gradient.extend([
                    -2.0 * Self::V0 * bell * tanh,
                    Self::K * (1.0 - y) * y + self.steady + self.growing * tanh * tanh,
                    Self::K * r[2],
                ]);
                if self.bent > 0.0 {
                    let [bend, slope, _] = self.bend(r[2]);
                    let at = gradient.len() - d;
                    *energy.last_mut().expect("an energy") +=
                        (1.0 + tanh * tanh) * bend - 0.5 * Self::K * r[2] * r[2];
                    gradient[at] += 2.0 * tanh * bell * bend;
                    gradient[at + 2] = (1.0 + tanh * tanh) * slope;
                }
                if self.places > self.lost_from {
                    gradient.truncate(gradient.len() - d);
                    gradient.extend([f64::NAN; 3]);
                }
            }
            PesDeriv {
                energy,
                gradient: (deriv > 0).then_some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let (tanh, y) = (x[0].tanh(), (-x[1]).exp());
            let bell = 1.0 - tanh * tanh;
            let mut product = vec![
                2.0 * Self::V0 * bell * (2.0 * tanh * tanh - bell) * v[0],
                Self::K * y * (2.0 * y - 1.0) * v[1],
                Self::K * v[2],
            ];
            if self.bent > 0.0 {
                let [bend, slope, curvature] = self.bend(x[2]);
                let across = 2.0 * tanh * bell * slope;
                product[0] += 2.0 * bell * (bell - 2.0 * tanh * tanh) * bend * v[0] + across * v[2];
                product[2] = across * v[0] + (1.0 + tanh * tanh) * curvature * v[2];
            }
            Ok(product)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }

        fn curvature_without_surface_calls(&self) -> bool {
            self.fitted
        }
    }

    /// `β` of 26 K, half of the crossover temperature.
    const BETA: f64 = 1.0 / (crate::spectral::KB_DEFAULT * 26.0);

    fn rate(pes: &mut Barrier, calls: u64) -> Result<(ColdRate, f64, u64), SiError> {
        // The saddle as the forces have it.
        let y = 0.5 + (0.25 + pes.steady / Barrier::K).sqrt();
        let saddle = [0.0, -y.ln(), pes.bent];
        let system = ColdSystem {
            masses: &MASSES,
            x_ts: &saddle,
            e_ts: pes.evaluate(&saddle, 1, 3, 0).energy[0],
            molecule: false,
            periodic: false,
        };
        let mut orbit = None;
        let rate = found_or_on_the_surface(
            pes,
            &system,
            BETA,
            ColdOptions::default(),
            Default::default(),
            Missed::Refused,
            &mut |coeff: &[f64], k_count: usize, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )?;
        let orbit = orbit.expect("an orbit");
        let mut hessian = Vec::new();
        for (i, mass) in MASSES.iter().enumerate() {
            let mut unit = [0.0; 3];
            unit[i] = 1.0 / mass;
            hessian.extend(pes.product(&saddle, &unit)?);
        }
        let before = pes.places;
        pes.lost_from = pes.finite.saturating_add(before);
        let (part, asked) = ln_kappa_force_error(pes, &system, BETA, &orbit, calls, 1e-4, &hessian);
        assert_eq!(asked, pes.places - before);
        Ok((rate, part?, asked))
    }

    #[test]
    fn an_error_that_grows_along_the_orbit_is_in_the_part() -> Result<(), SiError> {
        let clean = rate(&mut Barrier::new(0.0, 0.0), 1000)?;
        assert_eq!(clean.1, 0.0);
        for growing in [1e-4, -1e-4, 1e-5] {
            let (found, part, _) = rate(&mut Barrier::new(0.0, growing), 1000)?;
            let moved = (found.log_kappa - clean.0.log_kappa).abs();
            assert!(moved > found.bar + clean.0.bar, "{moved} {}", found.bar);
            let share = part / MARGIN / moved;
            assert!((0.8..1.2).contains(&share), "{growing}: {part} {moved}");
        }
        Ok(())
    }

    /// The same error at the saddle takes it out of `ln κ` where the shift stays the same.
    #[test]
    fn an_error_that_does_not_change_has_no_part() -> Result<(), SiError> {
        assert_eq!(rate(&mut Barrier::new(1e-4, 0.0), 1000)?.1, 0.0);
        Ok(())
    }

    /// The shift of a saddle that is bent by less than the step is long, and what Simpson's rule
    /// leaves along it is no error of the forces.
    #[test]
    fn right_forces_have_no_part_where_the_saddle_is_hardly_bent() -> Result<(), SiError> {
        for bent in [5e-4, 1e-3, 3e-3, 1e-2, 0.1] {
            let mut barrier = Barrier::new(0.0, 0.0);
            barrier.bent = bent;
            let (_, part, asked) = rate(&mut barrier, 1000)?;
            assert_eq!(part, 0.0, "{bent}: {asked} calls");
        }
        Ok(())
    }

    /// An error of the forces keeps its part there. What is left of Simpson's rule can double it,
    /// because a shorter step has to take away half of it or more.
    #[test]
    fn a_hardly_bent_saddle_does_not_hide_an_error() -> Result<(), SiError> {
        let (_, straight, _) = rate(&mut Barrier::new(0.0, 1e-4), 1000)?;
        for bent in [1e-3, 1e-2] {
            let mut barrier = Barrier::new(0.0, 1e-4);
            barrier.bent = bent;
            let (_, part, _) = rate(&mut barrier, 1000)?;
            assert!(
                (0.8..2.2).contains(&(part / straight)),
                "{bent}: {part} {straight}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_short_row_is_compared_at_fewer_points() -> Result<(), SiError> {
        let asked = |calls| rate(&mut Barrier::new(0.0, 1e-4), calls);
        let (_, part, most) = asked(10_000)?;
        let (_, rough, least) = asked(0)?;
        let vibrations = 1 + 2 * 2;
        assert_eq!((most, least), (vibrations + 33 + 4, vibrations + 12 + 4));
        assert!((rough / part - 1.0).abs() < 0.3, "{rough} {part}");
        for calls in [500, 700] {
            assert!(asked(calls)?.2 as f64 <= SHARE * calls as f64);
        }
        Ok(())
    }

    /// A force that is not finite is no error of zero, neither about the saddle nor on the orbit.
    #[test]
    fn a_force_that_is_not_finite_is_no_part_of_zero() {
        let about_the_saddle = 1 + 2 * 2;
        for finite in [
            0,
            about_the_saddle - 1,
            about_the_saddle,
            about_the_saddle + 4,
        ] {
            let mut barrier = Barrier::new(0.0, 1e-4);
            barrier.finite = finite;
            let found = rate(&mut barrier, 1000).map(|(_, part, _)| part);
            assert!(
                matches!(found, Err(SiError::NonFinite { .. })),
                "{finite}: {found:?}"
            );
        }
    }

    #[test]
    fn a_fitted_surface_is_not_asked() -> Result<(), SiError> {
        let mut fitted = Barrier::new(0.0, 1e-4);
        fitted.fitted = true;
        let (_, part, asked) = rate(&mut fitted, 1000)?;
        assert_eq!((part, asked), (0.0, 0));
        Ok(())
    }
}
