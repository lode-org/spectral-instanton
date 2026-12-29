//! Whether the energies along an orbit belong to its gradients.
//!
//! The orbit follows the gradients alone, and its action takes the energies. A
//! step of the energy that leaves the gradients as they are moves the action and
//! nothing else, so no comparison of gradients sees it. The energies come with the
//! gradients, and the integral of `∇V · x_φ` says what they have to be.

use std::f64::consts::PI;

use crate::chirp::ChirpGrid;
use crate::dct;
use crate::error::SiError;
use crate::forcegate::{LARGEST_ENERGY_JUMP, WRONG_STATE};
use crate::pes::Pes;

/// Bisections of the line from the saddle to the orbit, which take
/// `2^LINE_LEVELS - 1` gradients.
const LINE_LEVELS: usize = 4;

/// Smallest share of a bar that is worth a part of its own.
const SMALLEST_SHARE: f64 = 0.01;

/// Range of `V(φ_t) − ∫₀^{φ_t} ∇V · x_φ dφ` over the nodes `φ_t = π t / m`.
/// Refused above [`LARGEST_ENERGY_JUMP`].
///
/// `gradient` and `velocity`, which is `x_φ`, have one row for each energy.
/// `jumps` has the places `φ` where `∇V · x_φ` jumps and by how much. The nodes
/// do not resolve a jump, so its share of the integral is taken in closed form.
pub(crate) fn along(
    energy: &[f64],
    gradient: &[f64],
    velocity: &[f64],
    jumps: &[(f64, f64)],
) -> Result<f64, SiError> {
    let nodes = energy.len();
    if nodes < 2 || gradient.len() != velocity.len() || gradient.len() % nodes != 0 {
        return Err(SiError::value(
            "the energies and gradients of an orbit differ in number",
        ));
    }
    let d = gradient.len() / nodes;
    let mut slope: Vec<f64> = gradient
        .chunks_exact(d)
        .zip(velocity.chunks_exact(d))
        .map(|(g, v)| dot(g, v))
        .collect();
    // `∇V · x_φ` is odd in `φ`. Its sine series integrates term by term.
    let m = nodes - 1;
    let phi = |t: usize| PI * t as f64 / m as f64;
    // A step less the line that leaves it odd about both ends.
    for &(place, jump) in jumps {
        for (t, slope) in slope.iter_mut().enumerate() {
            let step = if phi(t) > place { 1.0 } else { 0.0 };
            *slope -= jump * (step - phi(t) / PI);
        }
    }
    let mut series = dct::dst_project(&slope, m, m, 1, 2.0 * PI)?;
    for (k, coefficient) in series.iter_mut().enumerate().skip(1) {
        *coefficient /= -(k as f64) * PI;
    }
    let mut work = dct::cc_synthesize(&series, m, 1, m)?;
    for &(place, jump) in jumps {
        for (t, work) in work.iter_mut().enumerate() {
            *work += jump * ((phi(t) - place).max(0.0) - phi(t) * phi(t) / (2.0 * PI));
        }
    }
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

/// What the sum over the nodes of `grid` has too much of `∫₀^β V dτ` where the
/// slope of `V` jumps by `jumps`, as in [`along`].
///
/// The sum is the trapezoidal rule, exact to all orders for a smooth period. A
/// jump `s` of the slope at the part `u` of a step `h` adds
/// `s h² (u (1 - u) / 2 - 1/12)`, and the orbit passes each place twice.
pub(crate) fn missed_by_the_nodes(grid: &ChirpGrid, jumps: &[(f64, f64)]) -> Result<f64, SiError> {
    let step = PI / grid.m as f64;
    let mut sum = 0.0;
    for &(place, jump) in jumps {
        let part = (place / step).fract();
        let time = grid.beta / (2.0 * PI) * grid.map.inverse(place)?.g;
        sum += 2.0 * time * jump * step * step * (0.5 * part * (1.0 - part) - 1.0 / 12.0);
    }
    Ok(sum)
}

/// Refuse a saddle whose energy does not belong to the surface of the orbit.
/// The number of gradients that it took.
///
/// The gradient of the saddle is zero. Its energy and that of the nearest point
/// of the orbit fit the trapezoid of their gradients on most orbits, which takes
/// no gradient. Otherwise the line between the two is bisected until the integral
/// is known well enough to decide. A line that stays undecided passes.
pub(crate) fn from_saddle<P: Pes>(
    pes: &mut P,
    (x_ts, e_ts): (&[f64], f64),
    path: &[f64],
    energy: &[f64],
    gradient: &[f64],
) -> Result<u64, SiError> {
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
        return Ok(0);
    };
    let rise = energy[nearest] - e_ts;
    let mut trapezoid = 0.5 * dot(&gradient[nearest * d..(nearest + 1) * d], &line);
    let mut row = vec![trapezoid];
    let mut taken = 0_usize;
    let mut change = f64::INFINITY;
    for level in 0..=LINE_LEVELS {
        if level > 0 {
            let points = 1_usize << (level - 1);
            let width = 1.0 / points as f64;
            let xs: Vec<f64> = (0..points)
                .flat_map(|i| {
                    let s = (i as f64 + 0.5) * width;
                    x_ts.iter().zip(&line).map(move |(ts, a)| ts + s * a)
                })
                .collect();
            let middle = pes
                .evaluate(&xs, points, d, 1)
                .gradient
                .ok_or_else(no_gradient)?;
            taken += points;
            let sum: f64 = middle.chunks_exact(d).map(|g| dot(g, &line)).sum();
            trapezoid = 0.5 * (trapezoid + width * sum);
            // Romberg's extrapolation.
            let mut next = vec![trapezoid];
            let mut power = 1.0;
            for before in &row {
                power *= 4.0;
                let finer = next[next.len() - 1];
                next.push(finer + (finer - before) / (power - 1.0));
            }
            change = (next[level] - row[level - 1]).abs();
            row = next;
        }
        let miss = (rise - row[level]).abs();
        if miss <= LARGEST_ENERGY_JUMP {
            break;
        }
        if change <= 0.1 * LARGEST_ENERGY_JUMP {
            return Err(SiError::runtime(format!(
                "the energy of the saddle does not fit the energies along the orbit: the gradients between them leave {miss:.1e} hartree. {WRONG_STATE}"
            )));
        }
    }
    Ok(taken as u64)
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
        cold_ln_kappa, cold_ln_kappa_interpolated, coupled_masses, uniform_ln_kappa, ColdOptions,
        ColdSystem, CoupledWell, DirectionalProduct, PesDeriv, KB_DEFAULT,
    };

    const X_TS: [f64; 2] = [0.0, 0.0];

    /// An energy of one parabola with a corner has a closed integral, and the sum
    /// over the nodes misses it wherever between two of them the corner is.
    #[test]
    fn a_corner_of_the_energy_between_two_nodes_is_whole() {
        let (beta, m, jump) = (700.0, 24, 3.0e-3);
        let grid = ChirpGrid::new(crate::chirp::ChirpMap::plain(1.0).unwrap(), beta, m).unwrap();
        for place in [0.3, 1.0, 0.5 * PI, 2.0, 2.99] {
            let sum: f64 = (grid.phi.iter().zip(&grid.weights).zip(&grid.rate))
                .map(|((phi, weight), rate)| {
                    let energy = (phi - place).max(0.0) - phi * phi / (2.0 * PI);
                    2.0 * weight * jump * energy / rate
                })
                .sum();
            let half = 0.5 * (PI - place).powi(2) - PI * PI / 6.0;
            let whole = beta / PI * jump * half;
            let missed = missed_by_the_nodes(&grid, &[(place, jump)]).unwrap();
            assert!(missed.abs() > 1.0e-4, "{place} {missed}");
            assert!(
                (sum - missed - whole).abs() < 1.0e-12,
                "{place} {sum} {missed} {whole}"
            );
        }
    }

    /// The proton model, with `jump` added to the energy beyond `x = place`.
    struct Jump {
        well: CoupledWell,
        place: f64,
        jump: f64,
        gradients: usize,
    }

    impl Jump {
        fn new(place: f64, jump: f64) -> Self {
            Self {
                well: CoupledWell::new(1.0),
                place,
                jump,
                gradients: 0,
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

    fn rates(place: f64, jump: f64, e_ts: f64) -> [Rate; 3] {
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
        [cold, uniform, interpolated]
    }

    /// `V = 0.02 x² + 10⁻³ max(0, x − 0.2)` on `x = cos φ`. The nodes do not
    /// resolve the jump of the gradient, and the energies fit it all the same.
    #[test]
    fn a_jump_of_the_gradient_is_no_misfit_of_the_energies() {
        let (jump, crease, m) = (1e-3, 0.2_f64, 48);
        let (mut energy, mut gradient, mut velocity) = (Vec::new(), Vec::new(), Vec::new());
        for t in 0..=m {
            let phi = PI * t as f64 / m as f64;
            let x = phi.cos();
            energy.push(0.02 * x * x + jump * (x - crease).max(0.0));
            gradient.push(0.04 * x + if x > crease { jump } else { 0.0 });
            velocity.push(-phi.sin());
        }
        let place = crease.acos();
        let step = (place, jump * place.sin());
        let blind = along(&energy, &gradient, &velocity, &[]).expect("a fit");
        let seen = along(&energy, &gradient, &velocity, &[step]).expect("a fit");
        assert!(blind > 5e-6 && seen < 0.05 * blind, "{blind:e} {seen:e}");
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
        let smooth = rates(f64::INFINITY, 0.0, saddle_energy());
        let jumped = rates(0.3, 2e-5, saddle_energy());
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
        let taken = from_saddle(&mut pes, (&X_TS, e_ts), &x, &energy, &gradient);
        assert_eq!((taken.expect("near"), pes.gradients), (0, 0));

        let (x, energy, gradient) = end(&mut pes, [1.5, 0.2]);
        let taken = from_saddle(&mut pes, (&X_TS, e_ts), &x, &energy, &gradient).expect("far");
        assert!(taken > 0 && taken <= 15, "{taken}");
        assert_eq!(taken, pes.gradients as u64);
        from_saddle(&mut pes, (&X_TS, e_ts + 3e-4), &x, &energy, &gradient)
            .expect_err("a jump on the way");
    }
}
