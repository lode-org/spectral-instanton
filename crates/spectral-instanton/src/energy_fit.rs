//! Whether the energies along an orbit belong to its gradients.
//!
//! The orbit follows the gradients alone, and its action takes the energies. A
//! step of the energy that leaves the gradients as they are moves the action and
//! nothing else, so no comparison of gradients sees it. The energies come with the
//! gradients, and the integral of `∇V · x_φ` says what they have to be.

use std::f64::consts::PI;

use crate::dct;
use crate::error::SiError;
use crate::forcegate::{LARGEST_ENERGY_JUMP, WRONG_STATE};
use crate::pes::Pes;

/// Bisections of the line from the saddle to the orbit, which take
/// `2^LINE_LEVELS - 1` gradients.
const LINE_LEVELS: usize = 6;

/// Change of the integral over the line, by the misfit, below which another bisection
/// says no more about it.
const SMALLEST_CHANGE: f64 = 0.1;

/// How close two atoms may come on the line, by the smaller of their distances at its ends.
const CLOSEST: f64 = 0.75;

/// Points of the line at which the distances of the atoms are looked at.
const LOOKS: usize = 16;

/// Steps that take the middle of a bowed line to its distances.
const BOW_STEPS: usize = 200;

/// Smallest share of a bar that is worth a part of its own.
pub(crate) const SMALLEST_SHARE: f64 = 0.01;

/// Range of `V(φ_t) − ∫₀^{φ_t} ∇V · x_φ dφ` over the nodes `φ_t = π t / m`.
/// Refused above [`LARGEST_ENERGY_JUMP`].
///
/// `gradient` and `velocity`, which is `x_φ`, have one row for each energy.
pub(crate) fn along(energy: &[f64], gradient: &[f64], velocity: &[f64]) -> Result<f64, SiError> {
    let nodes = energy.len();
    if nodes < 2 || gradient.len() != velocity.len() || gradient.len() % nodes != 0 {
        return Err(SiError::value(
            "the energies and gradients of an orbit differ in number",
        ));
    }
    let d = gradient.len() / nodes;
    let slope: Vec<f64> = gradient
        .chunks_exact(d)
        .zip(velocity.chunks_exact(d))
        .map(|(g, v)| dot(g, v))
        .collect();
    // `∇V · x_φ` is odd in `φ`. Its sine series integrates term by term.
    let m = nodes - 1;
    let mut series = dct::dst_project(&slope, m, m, 1, 2.0 * PI)?;
    for (k, coefficient) in series.iter_mut().enumerate().skip(1) {
        *coefficient /= -(k as f64) * PI;
    }
    let work = dct::cc_synthesize(&series, m, 1, m)?;
    let (low, high) = energy
        .iter()
        .zip(&work)
        .map(|(energy, work)| energy - work)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), left| {
            (low.min(left), high.max(left))
        });
    let range = high - low;
    if range <= LARGEST_ENERGY_JUMP {
        return Ok(range);
    }
    Err(SiError::runtime(format!(
        "the energies of the surface along the orbit do not fit its gradients: they move apart by {range:.1e} hartree. {WRONG_STATE}"
    )))
}

/// How far the energy of the saddle is from what the gradients between it and the
/// orbit say, in hartree, and the number of gradients that this took. Positive where the
/// orbit is too high. Refused above [`LARGEST_ENERGY_JUMP`].
///
/// The gradient of the saddle is zero. Its energy and that of the nearest point of
/// the orbit are compared with the trapezoid of their gradients, which takes no
/// gradient. The line between the two is bisected until they fit to `enough`, or
/// until the integral is known well enough to say that they do not. What is not
/// known of the integral after the last bisection counts as part of the misfit. One
/// up to `enough` is as good as none and comes back as zero.
///
/// A surface that needs no calls is a model made from the points of an orbit. It has
/// an error of its own off that orbit, so there a misfit below the limit means nothing.
///
/// Where a straight line takes atoms through each other, as it does to an orbit that an
/// internal rotation has turned to the other side of the axis, the line is bowed around
/// ([`bow`]). If no bow keeps the atoms apart, an integral that is not known after the last
/// bisection says nothing.
pub(crate) fn from_saddle<P: Pes>(
    pes: &mut P,
    (x_ts, e_ts): (&[f64], f64),
    path: &[f64],
    energy: &[f64],
    gradient: &[f64],
    enough: f64,
) -> Result<(f64, u64), SiError> {
    let d = x_ts.len();
    let away = |t: usize| -> Vec<f64> {
        path[t * d..(t + 1) * d]
            .iter()
            .zip(x_ts)
            .map(|(x, ts)| x - ts)
            .collect()
    };
    let Some((nearest, line)) = (0..energy.len())
        .map(|t| (t, away(t)))
        .min_by(|(_, a), (_, b)| dot(a, a).total_cmp(&dot(b, b)))
    else {
        return Ok((0.0, 0));
    };
    let model = pes.values_without_surface_calls();
    let (bow, apart) = bow(x_ts, &line);
    let enough = if model { LARGEST_ENERGY_JUMP } else { enough };
    let rise = energy[nearest] - e_ts;
    let mut trapezoid = 0.5
        * dot(
            &gradient[nearest * d..(nearest + 1) * d],
            &along_line(&line, &bow, 1.0),
        );
    let mut row = vec![trapezoid];
    let mut taken = 0_usize;
    let mut left = rise - trapezoid;
    let mut misfit = left.abs();
    let mut known = true;
    for level in 1..=LINE_LEVELS {
        if misfit <= enough {
            break;
        }
        let points = 1_usize << (level - 1);
        let width = 1.0 / points as f64;
        let at = |i: usize| (i as f64 + 0.5) * width;
        let xs: Vec<f64> = (0..points)
            .flat_map(|i| on_line(x_ts, &line, &bow, at(i)))
            .collect();
        let middle = pes
            .evaluate(&xs, points, d, 1)
            .gradient
            .ok_or_else(no_gradient)?;
        taken += points;
        let sum: f64 = (middle.chunks_exact(d).enumerate())
            .map(|(i, g)| dot(g, &along_line(&line, &bow, at(i))))
            .sum();
        trapezoid = 0.5 * (trapezoid + width * sum);
        // Romberg's extrapolation.
        let mut next = vec![trapezoid];
        let mut power = 1.0;
        for before in &row {
            power *= 4.0;
            let finer = next[next.len() - 1];
            next.push(finer + (finer - before) / (power - 1.0));
        }
        let miss = (rise - next[level]).abs();
        let change = (next[level] - row[level - 1]).abs();
        if !(miss + change).is_finite() {
            // A model of the surface that ends before the saddle.
            break;
        }
        left = rise - next[level];
        row = next;
        misfit = miss + change;
        known = misfit <= enough || change <= SMALLEST_CHANGE * miss;
        if miss > LARGEST_ENERGY_JUMP {
            if change <= 0.1 * LARGEST_ENERGY_JUMP {
                return Err(SiError::runtime(format!(
                    "the energy of the saddle does not fit the energies along the orbit: the gradients between them leave {miss:.1e} hartree. {WRONG_STATE}"
                )));
            }
        } else if change <= SMALLEST_CHANGE * miss {
            break;
        }
    }
    let fits = model || misfit <= enough || !(apart || known);
    let signed = if fits { 0.0 } else { misfit.copysign(left) };
    Ok((signed, taken as u64))
}

/// The point at `s` of the line: `x_ts + s line`, and with a bow
/// `x_ts + (1 - cos πs) / 2 line + sin πs bow`, which is the arc of a turn by half a period.
fn on_line(x_ts: &[f64], line: &[f64], bow: &[f64], s: f64) -> Vec<f64> {
    let (share, aside) = if is_straight(bow) {
        (s, 0.0)
    } else {
        let (sine, cosine) = rgsafemath_core::sincos_certified(PI * s);
        (0.5 * (1.0 - cosine), sine)
    };
    (x_ts.iter().zip(line).zip(bow))
        .map(|((ts, a), b)| ts + share * a + aside * b)
        .collect()
}

/// The derivative of [`on_line`] by `s`.
fn along_line(line: &[f64], bow: &[f64], s: f64) -> Vec<f64> {
    if is_straight(bow) {
        return line.to_vec();
    }
    let (sine, cosine) = rgsafemath_core::sincos_certified(PI * s);
    (line.iter().zip(bow))
        .map(|(a, b)| PI * (0.5 * sine * a + cosine * b))
        .collect()
}

fn is_straight(bow: &[f64]) -> bool {
    bow.iter().all(|b| *b == 0.0)
}

/// How far the middle of the line from `x_ts` to `x_ts + line` has to go aside to keep the
/// atoms apart, and whether it does. Zero where the straight line keeps them apart.
///
/// The middle of a turn by half a period lies a quarter of it away from the straight line,
/// across the axis. From there the atoms move until each pair has the mean of its distances
/// at the two ends, as well as they can (Guttman's transform). The axis is not known, so
/// each Cartesian one is tried in both directions.
fn bow(x_ts: &[f64], line: &[f64]) -> (Vec<f64>, bool) {
    let d = x_ts.len();
    let straight = vec![0.0; d];
    if !atoms_meet(x_ts, line, &straight) {
        return (straight, true);
    }
    let end = on_line(x_ts, line, &straight, 1.0);
    let middle = on_line(x_ts, line, &straight, 0.5);
    let mut best: Option<(f64, Vec<f64>)> = None;
    for turn in 0..6 {
        let (one, other) = ((turn + 1) % 3, (turn + 2) % 3);
        let side = if turn < 3 { 0.5 } else { -0.5 };
        let mut x = middle.clone();
        for (x, a) in x.chunks_exact_mut(3).zip(line.chunks_exact(3)) {
            x[one] -= side * a[other];
            x[other] += side * a[one];
        }
        let mut strain = f64::INFINITY;
        for _ in 0..BOW_STEPS {
            (x, strain) = to_mean_distances(&x, x_ts, &end);
        }
        let bow: Vec<f64> = x.iter().zip(&middle).map(|(x, m)| x - m).collect();
        if best.as_ref().is_none_or(|(least, _)| strain < *least) && !atoms_meet(x_ts, line, &bow) {
            best = Some((strain, bow));
        }
    }
    best.map_or((straight, false), |(_, bow)| (bow, true))
}

/// One step of `x` to the means of the distances in `from` and `to`, and the sum of the
/// squares by which `x` misses them.
fn to_mean_distances(x: &[f64], from: &[f64], to: &[f64]) -> (Vec<f64>, f64) {
    let atoms = x.len() / 3;
    let mut next = x.to_vec();
    let mut strain = 0.0;
    for (k, next) in next.iter_mut().enumerate().take(3 * atoms) {
        *next = (0..atoms).map(|i| x[3 * i + k % 3]).sum::<f64>() / atoms as f64;
    }
    for i in 0..atoms {
        for j in 0..i {
            let between = pair(x, i, j);
            let distance = norm(&between);
            let mean = 0.5 * (norm(&pair(from, i, j)) + norm(&pair(to, i, j)));
            strain += (distance - mean) * (distance - mean);
            if distance.is_nan() || distance <= 0.0 {
                continue;
            }
            for (k, between) in between.iter().enumerate() {
                let push = mean * between / (distance * atoms as f64);
                next[3 * i + k] -= push;
                next[3 * j + k] += push;
            }
        }
    }
    (next, strain)
}

/// Whether two atoms come closer than [`CLOSEST`] on the line.
fn atoms_meet(x_ts: &[f64], line: &[f64], bow: &[f64]) -> bool {
    let atoms = x_ts.len() / 3;
    let straight = is_straight(bow);
    let end = on_line(x_ts, line, bow, 1.0);
    let looks: Vec<Vec<f64>> = (1..LOOKS)
        .map(|i| on_line(x_ts, line, bow, i as f64 / LOOKS as f64))
        .collect();
    (0..atoms).any(|i| {
        (i + 1..atoms).any(|j| {
            let (start, way) = (pair(x_ts, i, j), pair(line, i, j));
            let limit = CLOSEST * norm(&start).min(norm(&pair(&end, i, j)));
            if !straight {
                return looks.iter().any(|x| norm(&pair(x, i, j)) < limit);
            }
            let length = dot(&way, &way);
            if length.is_nan() || length <= 0.0 {
                return false;
            }
            let s = (-dot(&start, &way) / length).clamp(0.0, 1.0);
            let near: Vec<f64> = start.iter().zip(&way).map(|(a, w)| a + s * w).collect();
            norm(&near) < limit
        })
    })
}

/// From atom `i` to atom `j`.
fn pair(x: &[f64], i: usize, j: usize) -> [f64; 3] {
    std::array::from_fn(|k| x[3 * j + k] - x[3 * i + k])
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub(crate) fn no_gradient() -> SiError {
    SiError::runtime("the surface returned no gradient on the orbit")
}

/// `error` where it matters beside `bar`.
pub(crate) fn charge(error: f64, bar: f64) -> Option<f64> {
    (error > SMALLEST_SHARE * bar).then_some(error)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cold_ln_kappa, cold_ln_kappa_interpolated, cold_ln_kappa_with_curvature,
        cold_ln_kappa_with_options, coupled_masses, uniform_ln_kappa, ColdCurvature, ColdOptions,
        ColdSystem, CoupledWell, DirectionalProduct, NodalUpdate, PesDeriv, KB_DEFAULT,
    };

    const X_TS: [f64; 2] = [0.0, 0.0];

    /// The proton model, with `jump` added to the energy beyond `x = place`.
    struct Jump {
        well: CoupledWell,
        place: f64,
        jump: f64,
        gradients: usize,
        model: bool,
    }

    impl Jump {
        fn new(place: f64, jump: f64) -> Self {
            Self {
                well: CoupledWell::new(1.0),
                place,
                jump,
                gradients: 0,
                model: false,
            }
        }
    }

    impl Pes for Jump {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            self.gradients += n_geom;
            let mut got = self.well.evaluate(xs, n_geom, n_dof, deriv);
            for (energy, x) in got.energy.iter_mut().zip(xs.chunks(n_dof)) {
                *energy += if x[0] > self.place { self.jump } else { 0.0 };
            }
            got
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            self.well.directional(x, v)
        }

        fn values_without_surface_calls(&self) -> bool {
            self.model
        }
    }

    fn system(masses: &[f64], e_ts: f64) -> ColdSystem<'_> {
        ColdSystem {
            masses,
            x_ts: &X_TS,
            e_ts,
            molecule: false,
            periodic: false,
        }
    }

    fn saddle_energy() -> f64 {
        CoupledWell::new(1.0).evaluate(&X_TS, 1, 2, 0).energy[0]
    }

    /// `ln κ`, the bar and its part from the energies at 150 K.
    type Rate = Result<(f64, f64, Option<f64>), SiError>;

    fn rates(place: f64, jump: f64, e_ts: f64) -> [Rate; 5] {
        let masses = coupled_masses();
        let cold = cold_ln_kappa(
            &mut Jump::new(place, jump),
            &system(&masses, e_ts),
            1.0 / (KB_DEFAULT * 150.0),
        )
        .map(|rate| (rate.log_kappa, rate.bar, rate.energy_bar));
        let uniform = uniform_ln_kappa(&mut Jump::new(place, jump), &system(&masses, e_ts), 150.0)
            .map(|rate| (rate.log_kappa, rate.bar, rate.energy_bar));
        let interpolated = cold_ln_kappa_interpolated(
            &mut Jump::new(place, jump),
            &system(&masses, e_ts),
            1.0 / (KB_DEFAULT * 150.0),
            ColdOptions::default(),
        )
        .map(|found| (found.rate.log_kappa, found.rate.bar, found.rate.energy_bar));
        let [powell, bofill] = [NodalUpdate::Powell, NodalUpdate::Bofill].map(|update| {
            cold_ln_kappa_with_curvature(
                &mut Jump::new(place, jump),
                &system(&masses, e_ts),
                1.0 / (KB_DEFAULT * 150.0),
                ColdOptions::default(),
                ColdCurvature::Secant(update),
            )
            .map(|found| (found.rate.log_kappa, found.rate.bar, found.rate.energy_bar))
        });
        [cold, uniform, interpolated, powell, bofill]
    }

    #[test]
    fn a_jump_of_the_energy_on_the_orbit_has_no_rate() {
        for jump in [2e-4, -1e-2] {
            for rate in rates(0.3, jump, saddle_energy()) {
                let reason = rate.expect_err("a rate over a jump").to_string();
                assert!(reason.contains("along the orbit do not fit"), "{reason}");
            }
        }
    }

    #[test]
    fn a_jump_between_the_saddle_and_the_orbit_has_no_rate() {
        for rate in rates(f64::INFINITY, 0.0, saddle_energy() + 2e-4) {
            let reason = rate.expect_err("a rate over a jump").to_string();
            assert!(
                reason.contains("energy of the saddle does not fit"),
                "{reason}"
            );
        }
    }

    #[test]
    fn the_error_of_the_energies_asks_for_no_more_hessians() {
        // At 141 K the estimate of what is left is above the last change.
        let masses = coupled_masses();
        let [smooth, jumped] = [0.0, 2e-5].map(|jump| {
            cold_ln_kappa_interpolated(
                &mut Jump::new(0.3, jump),
                &system(&masses, saddle_energy()),
                1.0 / (KB_DEFAULT * 141.0),
                ColdOptions::default(),
            )
            .expect("rate")
        });
        assert!(jumped.rate.energy_bar.expect("a part") > ColdOptions::default().ln_kappa_target);
        assert_eq!(jumped.nodes, smooth.nodes);
    }

    #[test]
    fn a_smaller_jump_is_in_the_bar() {
        let on_the_orbit = rates(0.3, 2e-5, saddle_energy());
        let before_it = rates(f64::INFINITY, 0.0, saddle_energy() + 2e-5);
        for jumped in [on_the_orbit, before_it] {
            let smooth = rates(f64::INFINITY, 0.0, saddle_energy());
            for (smooth, jumped) in smooth.into_iter().zip(jumped) {
                let (exact, bar, part) = smooth.expect("smooth rate");
                assert_eq!(part, None);
                let (value, wide, part) = jumped.expect("rate");
                let miss = (value - exact).abs();
                assert!(
                    miss > 10.0 * bar && miss <= wide,
                    "{miss:e} {bar:e} {wide:e}"
                );
                assert!(part.expect("a part") > 0.5 * wide);
            }
        }
    }

    /// The bar of a certified rate is far below the usual accuracy.
    #[test]
    fn a_certified_rate_has_a_jump_below_the_usual_accuracy_in_its_bar() {
        let masses = coupled_masses();
        let beta = 1.0 / (KB_DEFAULT * 150.0);
        let jump = 1.5e-7 / beta;
        assert!(beta * jump < SMALLEST_SHARE * ColdOptions::default().ln_kappa_target);
        let [smooth, jumped] = [0.0, jump].map(|jump| {
            let mut pes = Jump::new(f64::INFINITY, 0.0);
            let system = system(&masses, saddle_energy() + jump);
            let mut options = ColdOptions::default();
            options.certify.strict = true;
            cold_ln_kappa_with_options(&mut pes, &system, beta, options).expect("rate")
        });
        assert_eq!(smooth.energy_bar, None);
        let miss = (jumped.log_kappa - smooth.log_kappa).abs();
        assert!(
            miss > smooth.bar && miss <= jumped.bar,
            "{miss:e} {jumped:?}"
        );
    }

    #[test]
    fn a_line_through_the_axis_of_a_turn_is_bowed_around_it() {
        // A methyl group with one more atom beside its axis.
        let turned = |angle: f64| -> Vec<f64> {
            let mut x = vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.8, 1.9, 0.0, -0.6];
            for third in 0..3 {
                let (sine, cosine) = (angle + 120.0 * f64::from(third)).to_radians().sin_cos();
                x.extend([2.0 * cosine, 2.0 * sine, 3.3]);
            }
            x
        };
        let start = turned(0.0);
        for (angle, meets) in [(0.0, false), (60.0, false), (120.0, true), (180.0, true)] {
            let line: Vec<f64> = turned(angle)
                .iter()
                .zip(&start)
                .map(|(b, a)| b - a)
                .collect();
            assert_eq!(atoms_meet(&start, &line, &[0.0; 18]), meets, "{angle}");
            let (bow, apart) = bow(&start, &line);
            assert!(apart && !atoms_meet(&start, &line, &bow), "{angle}");
            assert_eq!(bow.iter().any(|b| *b != 0.0), meets, "{angle}");
        }
    }

    /// One coordinate that is not a number spoils that coordinate and no other, and its
    /// pairs do not count as atoms that meet.
    #[test]
    fn a_pair_without_a_distance_is_left_out() {
        let end = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 3.0, 0.0];
        let mut x = end;
        x[0] = f64::NAN;
        let (next, strain) = to_mean_distances(&x, &end, &end);
        assert!(strain.is_nan());
        for (k, value) in next.iter().enumerate() {
            assert_eq!(value.is_nan(), k % 3 == 0, "{next:?}");
        }
        let meeting = [0.0, 0.0, 0.0, 0.0, 0.0, -4.0, 0.0, 0.0, 0.0];
        assert!(atoms_meet(&end, &meeting, &[0.0; 9]));
        let mut line = meeting;
        line[3] = f64::NAN;
        assert!(!atoms_meet(&end, &line, &[0.0; 9]));
    }

    #[test]
    fn two_atoms_that_change_places_turn_around_each_other() {
        let start = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
        let line = [0.0, 0.0, 2.0, 0.0, 0.0, -2.0];
        let (bow, apart) = bow(&start, &line);
        assert!(apart);
        let middle = on_line(&start, &line, &bow, 0.5);
        assert!((norm(&pair(&middle, 0, 1)) - 2.0).abs() < 1e-6);
    }

    #[test]
    fn the_line_from_the_saddle_takes_gradients_only_in_doubt() {
        let mut pes = Jump::new(f64::INFINITY, 0.0);
        let end = |pes: &mut Jump, x: [f64; 2]| {
            let got = pes.evaluate(&x, 1, 2, 1);
            pes.gradients = 0;
            (x, got.energy, got.gradient.expect("a gradient"))
        };
        let e_ts = saddle_energy();
        let (x, energy, gradient) = end(&mut pes, [0.01, 0.0]);
        let near = |pes: &mut Jump, enough: f64| {
            from_saddle(pes, (&X_TS, e_ts), &x, &energy, &gradient, enough).expect("near")
        };
        let (misfit, taken) = near(&mut pes, 1e-4);
        assert!(misfit == 0.0 && taken == 0 && pes.gradients == 0);
        let (misfit, taken) = near(&mut pes, 1e-12);
        assert!(misfit == 0.0 && taken > 0, "{misfit:e} {taken}");

        let (x, energy, gradient) = end(&mut pes, [1.5, 0.2]);
        let far = |pes: &mut Jump, e_ts: f64, enough: f64| {
            from_saddle(pes, (&X_TS, e_ts), &x, &energy, &gradient, enough)
        };
        let (misfit, taken) = far(&mut pes, e_ts, 1e-9).expect("far");
        assert!(
            misfit == 0.0 && taken > 0 && taken <= 63,
            "{misfit:e} {taken}"
        );
        assert_eq!(taken, pes.gradients as u64);
        let (misfit, _) = far(&mut pes, e_ts + 2e-5, 1e-9).expect("a small jump");
        // Both energies are near one hartree and have its rounding.
        assert!((misfit + 2e-5).abs() < 1e-12, "{misfit:e}");
        let (misfit, _) = far(&mut pes, e_ts - 2e-5, 1e-9).expect("a small jump");
        assert!((misfit - 2e-5).abs() < 1e-12, "{misfit:e}");
        pes.model = true;
        let (misfit, _) = far(&mut pes, e_ts + 2e-5, 1e-9).expect("a model");
        assert_eq!(misfit, 0.0);
        pes.model = false;
        far(&mut pes, e_ts + 3e-4, 1e-9).expect_err("a jump on the way");
    }
}
