//! What the coupling of two turns does to a rate that is integrated over each by itself.
//!
//! The integral over one turn has the other relaxed and harmonic at every angle. With `J_a`
//! and `J_b` those two integrals, `G` the one with both turns harmonic and `I` the one over
//! both together, the sum of the two changes of `ln κ` is wrong by
//!
//! ```text
//! ln J_a + ln J_b − ln G − ln I.
//! ```
//!
//! It is zero where the potential is a sum of one part for each turn, and also where both
//! turns are harmonic with a coupling between them. All four are taken here on the potential
//! along the orbit, whose groups are turned as rigid bodies.

use std::f64::consts::PI;

use super::{turn_atoms, Rotation, Turn};
use crate::error::SiError;
use crate::bend::dot;
use crate::pes::Pes;
use crate::step_error::Orbit;
use crate::ColdSystem;

/// Geometries along half of the orbit.
const BEADS: usize = 4;
/// Angles in a full turn, and the fewest in one period.
const FULL_TURN: usize = 24;
const FEWEST: usize = 8;
/// Step of the second derivatives, in radians.
const STEP: f64 = 1e-2;

/// The mean of the potential along an orbit, over `k_B T`, as a function of two turns.
struct Plane<'a, P: Pes> {
    pes: &'a mut P,
    beads: Vec<f64>,
    turns: [&'a Rotation; 2],
    beta: f64,
    d: usize,
    zero: f64,
    forces: u64,
}

impl<P: Pes> Plane<'_, P> {
    /// The potential above that of the orbit, and its slope along each turn.
    fn at(&mut self, angles: [f64; 2]) -> Result<(f64, [f64; 2]), SiError> {
        let mut x = self.beads.clone();
        for bead in x.chunks_exact_mut(self.d) {
            for (turn, angle) in self.turns.iter().zip(angles) {
                turn_atoms(bead, turn.axis, turn.rotor.iter().copied(), angle);
            }
        }
        let beads = x.len() / self.d;
        let found = self.pes.try_evaluate(&x, beads, self.d, 1)?;
        self.forces += beads as u64;
        let share = self.beta / beads as f64;
        let gradient = (found.gradient.as_ref())
            .ok_or_else(|| SiError::runtime("the surface gave no gradient"))?;
        let mut value = 0.0;
        let mut slopes = [0.0; 2];
        for (bead, energy) in found.energy.iter().enumerate() {
            value += share * energy;
            let own = bead * self.d..(bead + 1) * self.d;
            for (slope, turn) in slopes.iter_mut().zip(self.turns) {
                *slope += share * slope_of(turn, &x[own.clone()], &gradient[own.clone()]);
            }
        }
        let known = value.is_finite() && slopes.iter().all(|slope| slope.is_finite());
        if !known || found.energy.len() != beads {
            return Err(SiError::runtime(
                "the surface gave no finite energy where both groups were turned",
            ));
        }
        Ok((value - self.zero, slopes))
    }

    /// The two second derivatives of which turn `which` is one: with the first turn and
    /// with the second.
    fn curvature(&mut self, angles: [f64; 2], which: usize) -> Result<[f64; 2], SiError> {
        let mut moved = [angles; 2];
        moved[0][which] += STEP;
        moved[1][which] -= STEP;
        let (up, down) = (self.at(moved[0])?.1, self.at(moved[1])?.1);
        Ok([0, 1].map(|k| (up[k] - down[k]) / (2.0 * STEP)))
    }

    /// Relax turn `free` from `angles` with the other one held. Returns the potential, its
    /// slope along the held turn and the curvature along the free one.
    fn relax(&mut self, angles: &mut [f64; 2], free: usize) -> Result<(f64, f64, f64), SiError> {
        for _ in 0..40 {
            let (value, slopes) = self.at(*angles)?;
            let curvature = self.curvature(*angles, free)?[free];
            if !(curvature > 0.0) {
                return Err(SiError::runtime(
                    "one turn has no rest at a fixed angle of the other",
                ));
            }
            let step = -slopes[free] / curvature;
            if step.abs() < 1e-5 {
                return Ok((value, slopes[1 - free], curvature));
            }
            angles[free] += step.clamp(-0.3, 0.3);
        }
        Err(SiError::runtime(
            "one turn found no rest at a fixed angle of the other",
        ))
    }

    /// `ln` of the integral with both turns harmonic about the rest next to the orbit.
    fn harmonic(&mut self) -> Result<f64, SiError> {
        let mut rest = [0.0; 2];
        for _ in 0..40 {
            let (value, slope, across) = self.relax(&mut rest, 1)?;
            let [own, mixed] = self.curvature(rest, 0)?;
            let along = own - mixed * mixed / across;
            if !(along > 0.0) {
                return Err(SiError::runtime(
                    "the orbit is not at rest against both turns",
                ));
            }
            let shift = -slope / along;
            if shift.abs() < 1e-4 {
                return Ok(width(value, across) + 0.5 * (2.0 * PI / along).ln());
            }
            rest[0] += shift.clamp(-0.3, 0.3);
        }
        Err(SiError::runtime("the two turns found no rest"))
    }

    /// `ln` of the integral over the turn `held` with the other relaxed and harmonic.
    fn over_one(&mut self, held: usize, grid: Grid) -> Result<f64, SiError> {
        let free = 1 - held;
        let Grid { points, step } = grid;
        let mut logs = Vec::with_capacity(points);
        for (range, sense) in [(0..points / 2 + 1, 1.0), (1..points.div_ceil(2), -1.0)] {
            let mut angles = [0.0; 2];
            for k in range {
                angles[held] = sense * k as f64 * step;
                let (value, _, curvature) = self.relax(&mut angles, free)?;
                logs.push(width(value, curvature));
            }
        }
        Ok(ln_sum(&logs) + step.ln())
    }
}

/// `ln` of the Gaussian integral about a rest.
fn width(value: f64, curvature: f64) -> f64 {
    0.5 * (2.0 * PI / curvature).ln() - value
}

/// Equal steps over one period of a turn.
#[derive(Clone, Copy)]
struct Grid {
    points: usize,
    step: f64,
}

/// `dV/dφ` for a turn of the rotor about its axis.
fn slope_of(turn: &Rotation, x: &[f64], gradient: &[f64]) -> f64 {
    let at = |atom: usize| [x[3 * atom], x[3 * atom + 1], x[3 * atom + 2]];
    let (a, b) = (at(turn.axis[0]), at(turn.axis[1]));
    let g = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let length = dot(&g, &g).sqrt();
    let u = g.map(|v| v / length);
    (turn.rotor.iter())
        .map(|&atom| {
            let p = at(atom);
            let p = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
            let across = [
                u[1] * p[2] - u[2] * p[1],
                u[2] * p[0] - u[0] * p[2],
                u[0] * p[1] - u[1] * p[0],
            ];
            dot(&across, &gradient[3 * atom..3 * atom + 3])
        })
        .sum()
}

fn ln_sum(logs: &[f64]) -> f64 {
    let largest = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    largest
        + logs
            .iter()
            .map(|log| (log - largest).exp())
            .sum::<f64>()
            .ln()
}

/// By how much the sum of the changes of `ln κ` from the integrals over each of `turns` is
/// wrong, because the integral over both together is not their product, and the gradients
/// that this took.
pub(crate) fn coupling_of_turns<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    turns: [&Rotation; 2],
    orbit: &Orbit,
) -> Result<(f64, u64), SiError> {
    let mut grid = [Grid {
        points: 0,
        step: 0.0,
    }; 2];
    for (grid, turn) in grid.iter_mut().zip(turns) {
        let period = Turn::new(turn, pes, system, beta)?.period();
        let points = (FULL_TURN as f64 * period / (2.0 * PI)).round() as usize;
        let points = points.max(FEWEST);
        *grid = Grid {
            points,
            step: period / points as f64,
        };
    }
    let mut beads = Vec::with_capacity(BEADS * system.x_ts.len());
    for j in 0..BEADS {
        beads.extend(orbit.at(PI * (j as f64 + 0.5) / BEADS as f64)?);
    }
    let mut plane = Plane {
        pes,
        beads,
        turns,
        beta,
        d: system.x_ts.len(),
        zero: 0.0,
        forces: 0,
    };
    plane.zero = plane.at([0.0; 2])?.0;
    let each = plane.over_one(0, grid[0])? + plane.over_one(1, grid[1])?;
    let mut logs = Vec::with_capacity(grid[0].points * grid[1].points);
    for i in 0..grid[0].points {
        for j in 0..grid[1].points {
            let angles = [i as f64 * grid[0].step, j as f64 * grid[1].step];
            logs.push(-plane.at(angles)?.0);
        }
    }
    let together = ln_sum(&logs) + grid[0].step.ln() + grid[1].step.ln();
    let error = each - plane.harmonic()? - together;
    Ok((error, plane.forces))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anharmonic::tests::orbit_of;
    use crate::anharmonic::{path_sum, Held, Path, PathSettings};
    use crate::pes::{DirectionalProduct, PesDeriv};

    const AMU: f64 = 1_822.888_486_209;
    const RADIUS: f64 = 2.0;
    const HOLD: f64 = 0.4;

    /// Two light atoms, 4 and 5, on arcs about the parallel lines through atoms 0 and 1
    /// and through 2 and 3, and atom 6 on a barrier along `z`. The heavy atoms are on
    /// springs. With `A` the depth, the turns have
    /// `A [(1 − cos 3a) + (1 − cos 3b) + k sin 3a sin 3b + q (1 − cos 3a)(1 − cos 3b)]`.
    /// Away from the saddle `A` is `1 + grip` times as large.
    #[derive(Default)]
    struct TwoArcs {
        depth: f64,
        k: f64,
        q: f64,
        grip: f64,
    }

    impl TwoArcs {
        const BARRIER: f64 = 0.02;
        const WIDTH: f64 = 0.9;

        fn rest() -> Vec<f64> {
            let mut x = vec![0.0; 21];
            (x[5], x[6], x[9], x[11]) = (2.0, 8.0, 8.0, 2.0);
            (x[12], x[14]) = (RADIUS, 1.0);
            (x[15], x[17]) = (8.0 + RADIUS, 1.0);
            x[19] = 5.0;
            x
        }

        fn masses() -> Vec<f64> {
            let atoms = [200.0, 200.0, 200.0, 200.0, 1.0, 1.0, 1.0];
            atoms.iter().flat_map(|mass| [mass * AMU; 3]).collect()
        }

        fn turns() -> [Rotation; 2] {
            let turn = |axis, rotor, frame| Rotation {
                axis,
                rotor: vec![rotor],
                frame: vec![frame],
            };
            [turn([0, 1], 4, 2), turn([2, 3], 5, 0)]
        }

        /// Energy and gradient.
        fn at(&self, x: &[f64]) -> (f64, Vec<f64>) {
            let rest = Self::rest();
            let (mut energy, mut out) = (0.0, vec![0.0; 21]);
            let turning = |i: usize| (12..14).contains(&i) || (15..17).contains(&i) || i == 20;
            for i in (0..21).filter(|i| !turning(*i)) {
                energy += 0.5 * HOLD * (x[i] - rest[i]).powi(2);
                out[i] = HOLD * (x[i] - rest[i]);
            }
            let sech = (x[20] / Self::WIDTH).cosh().recip();
            energy += Self::BARRIER * (sech * sech - 1.0);
            out[20] =
                -2.0 * Self::BARRIER / Self::WIDTH * sech * sech * (x[20] / Self::WIDTH).tanh();
            // Position about the rest of each axis, `1 − cos 3φ`, `sin 3φ`.
            let arcs = [(12, 0.0), (15, 8.0)].map(|(at, centre)| {
                let (px, py) = (x[at] - centre, x[at + 1]);
                let r = px.hypot(py);
                energy += 0.5 * HOLD * (r - RADIUS).powi(2);
                out[at] += HOLD * (r - RADIUS) * px / r;
                out[at + 1] += HOLD * (r - RADIUS) * py / r;
                let (sin, cos) = (3.0 * py.atan2(px)).sin_cos();
                (at, [-py / (r * r), px / (r * r)], 1.0 - cos, sin)
            });
            let [(_, _, c, s), (_, _, d, t)] = arcs;
            let shape = c + d + self.k * s * t + self.q * c * d;
            let depth = self.depth * (1.0 + self.grip * (1.0 - sech * sech));
            energy += depth * shape;
            let growth = 2.0 / Self::WIDTH * sech * sech * (x[20] / Self::WIDTH).tanh();
            out[20] += self.depth * self.grip * growth * shape;
            let slopes = [
                s + self.k * (1.0 - c) * t + self.q * s * d,
                t + self.k * s * (1.0 - d) + self.q * c * t,
            ];
            for ((at, angle, ..), slope) in arcs.iter().zip(slopes) {
                for (k, angle) in angle.iter().enumerate() {
                    out[at + k] += 3.0 * depth * slope * angle;
                }
            }
            (energy, out)
        }
    }

    impl Pes for TwoArcs {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, _: u8) -> PesDeriv {
            let (energy, gradient): (Vec<f64>, Vec<Vec<f64>>) =
                xs.chunks_exact(d).map(|x| self.at(x)).unzip();
            PesDeriv {
                energy,
                gradient: Some(gradient.concat()),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let at = |step: f64| {
                let moved: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + step * v).collect();
                self.at(&moved).1
            };
            let h = 1e-3;
            let parts = [at(-2.0 * h), at(-h), at(h), at(2.0 * h)];
            Ok(DirectionalProduct {
                value: (0..x.len())
                    .map(|i| {
                        let [a, b, c, d] = [0, 1, 2, 3].map(|part: usize| parts[part][i]);
                        (a - 8.0 * b + 8.0 * c - d) / (12.0 * h)
                    })
                    .collect(),
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 64,
                scale: 1.0,
            })
        }
    }

    fn system<'a>(masses: &'a [f64], x_ts: &'a [f64]) -> ColdSystem<'a> {
        ColdSystem {
            masses,
            x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        }
    }

    /// The numbers are from a separate program, on 96 by 96 angles.
    #[test]
    fn the_coupling_is_the_error_of_the_product() {
        let (rest, masses) = (TwoArcs::rest(), TwoArcs::masses());
        let system = system(&masses, &rest);
        let beta = 1.0 / (crate::KB_DEFAULT * 150.0);
        let [one, other] = TwoArcs::turns();
        let mut plain = TwoArcs {
            depth: 1.0 / beta,
            ..TwoArcs::default()
        };
        let orbit = orbit_of(&mut plain, &system, beta).1;
        let error = |depth: f64, k: f64, q: f64| {
            let mut pes = TwoArcs {
                depth: depth / beta,
                k,
                q,
                grip: 0.0,
            };
            coupling_of_turns(&mut pes, &system, beta, [&one, &other], &orbit).map(|own| own.0)
        };
        for (depth, k, q, expected) in [
            (1.0, 0.0, 0.0, 0.0),
            (0.25, 0.4, 0.0, -0.107),
            (1.0, 0.4, 0.0, -0.067),
            (1.0, -0.4, 0.0, -0.067),
            (4.0, 0.4, 0.0, -0.025),
            (1.0, 0.0, 0.4, -0.074),
            (1.0, 0.0, -0.4, 0.212),
        ] {
            let found = error(depth, k, q).expect("a coupling");
            assert!(
                (found - expected).abs() < 1.5e-3,
                "{depth} {k} {q}: {found} {expected}"
            );
        }
        // The other turn has no rest at some angles.
        assert!(error(1.0, 1.4, 0.0).is_err());
    }

    /// Turns that are not coupled add their parts to the sum. With both held the path alone
    /// is left, in any order, also where they are coupled to each other and to the path.
    #[test]
    fn the_first_order_holds_two_turns_at_once() {
        let (rest, masses) = (TwoArcs::rest(), TwoArcs::masses());
        let system = system(&masses, &rest);
        let beta = 1.0 / (crate::KB_DEFAULT * 200.0);
        let turns = TwoArcs::turns();
        let mut pes = TwoArcs {
            depth: 1.5 / beta,
            ..TwoArcs::default()
        };
        let orbit = orbit_of(&mut pes, &system, beta).1;
        let stiffest = (HOLD / AMU).sqrt();
        let sum = |pes: &mut TwoArcs, which: &[usize]| {
            let held: Vec<Turn> = (which.iter())
                .map(|&k| Turn::new(&turns[k], pes, &system, beta).expect("a turn"))
                .collect();
            let held = match held.is_empty() {
                true => Held::Nothing,
                false => Held::Turns(&held),
            };
            let path = Path::Orbit {
                orbit: &orbit,
                held,
            };
            let settings = PathSettings::default();
            (path_sum(pes, &system, beta, stiffest, &[], &path, &settings).expect("a sum")).gamma
        };
        let none = sum(&mut pes, &[]);
        let (one, other) = (sum(&mut pes, &[0]), sum(&mut pes, &[1]));
        let path = sum(&mut pes, &[0, 1]);
        assert!((one - none).abs() > 0.02, "{none} {one}");
        let added = one + other - none;
        assert!((path - added).abs() < 2e-3, "{path} {added}");

        (pes.k, pes.q, pes.grip) = (0.3, 0.2, 0.8);
        let one = sum(&mut pes, &[0]);
        assert!((one - path).abs() > 0.01, "{one} {path}");
        // The axes and the other atoms move a little at a fixed angle.
        for order in [[0, 1], [1, 0]] {
            let both = sum(&mut pes, &order);
            assert!((both - path).abs() < 2e-3, "{both} {path}");
        }
    }
}
