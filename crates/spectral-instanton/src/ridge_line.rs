//! Low ridges beside the saddle that no orbit shows.
//!
//! A vibration of the saddle can lead over a ridge to a second pass although nothing couples
//! it to the reaction. The orbits then stay on the first pass and do not lean towards the
//! other one. Two energies along each vibration show such a ridge: at one quantum of the
//! harmonic energy the surface lies far below the parabola.

use std::f64::consts::PI;

use crate::cold::{system_motion, ColdSystem};
use crate::step_error::saddle_modes;
use crate::two_passes::{farthest, straightens, Pointer};
use crate::{linalg, Pes, SiError};

/// Energy at the place where the harmonic one is a quantum, in quanta, below which the line
/// is followed. Two passes with a ridge of 9 quanta between them have this.
const LOW: f64 = 0.84;
/// The same with a ridge of 3.5 quanta. Behind a higher one the pass lies farther away and is
/// wider than a step of [`FAR_STEP`].
const FAR: f64 = 0.75;
/// The same, below which the levels on the line say how far the second pass moves the rate.
/// Next to a higher ridge an orbit through both passes gains more than they show.
const LEVELS_BELOW: f64 = 0.5;
/// Step along the line in widths of the ground state, the most of them, and the energy in
/// quanta at which it ends.
const STEP: f64 = 0.2;
const FAR_STEP: f64 = 0.5;
const MOST_STEPS: usize = 60;
const TOO_HIGH: f64 = 9.0;
/// Part of a quantum that a place has to lie below the ridge.
const BEHIND: f64 = 0.02;
/// The energy in quanta below which that place can be a pass that takes part. Behind the hill
/// of a stretched bond the line falls a little too, and there is none.
const PASS_BELOW: f64 = 2.0;
/// The energy in quanta up to which the levels on the line see the surface, and the steps to
/// either side.
const LEVELS_TO: f64 = 8.0;
const LEVEL_STEPS: usize = 60;

/// The line along a vibration of the saddle, with a place behind a ridge on it.
#[derive(Clone, Debug)]
pub(crate) struct RidgeLine {
    pub pointer: Pointer,
    /// Whether the levels on the line say how far the rate moves.
    pub measures: bool,
    quantum: f64,
    /// Cartesian displacement for one width of the ground state.
    width: Vec<f64>,
}

fn energies<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    places: &[Vec<f64>],
) -> Result<Vec<f64>, SiError> {
    let found = pes.try_evaluate(&places.concat(), places.len(), system.x_ts.len(), 0)?;
    if found.energy.len() != places.len() {
        return Err(SiError::runtime(
            "the surface gave no energy beside the saddle",
        ));
    }
    Ok(found.energy.iter().map(|e| e - system.e_ts).collect())
}

fn moved(system: &ColdSystem<'_>, width: &[f64], widths: f64) -> Vec<f64> {
    (system.x_ts.iter().zip(width))
        .map(|(x, w)| x + widths * w)
        .collect()
}

/// The lowest place behind a ridge on the lines along the vibrations of the saddle. A place
/// that is reached by bending the molecule through a line is the saddle turned over, and does
/// not count. `hessian` is mass-weighted.
pub(crate) fn look<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    hessian: &[f64],
) -> Result<Option<RidgeLine>, SiError> {
    let modes = saddle_modes(system, system_motion(system)?, hessian)?;
    let lines: Vec<(f64, Vec<f64>)> = (modes.iter())
        .filter(|(curvature, _)| *curvature > 0.0)
        .map(|(curvature, mode)| {
            let quantum = curvature.sqrt();
            let width = (mode.iter().zip(system.masses))
                .map(|(v, mass)| v / (quantum * mass).sqrt())
                .collect();
            (quantum, width)
        })
        .collect();
    if lines.is_empty() {
        return Ok(None);
    }
    let sides = [1.0, -1.0];
    let places: Vec<Vec<f64>> = (lines.iter())
        .flat_map(|(_, width)| sides.map(|side| moved(system, width, side * 2.0_f64.sqrt())))
        .collect();
    let ends = energies(pes, system, &places)?;
    let mut best: Option<(f64, RidgeLine)> = None;
    for ((quantum, width), ends) in lines.iter().zip(ends.chunks_exact(2)) {
        for (side, end) in sides.iter().zip(ends) {
            if !end.is_finite() || *end >= LOW * quantum {
                continue;
            }
            let step = if *end < FAR * quantum { STEP } else { FAR_STEP };
            let Some((energy, start)) = behind(pes, system, *quantum, width, side * step)? else {
                continue;
            };
            let lower = best.as_ref().is_none_or(|(least, _)| energy < *least);
            if lower && !straightens(system, &start)? {
                let distance = farthest(&start, system.x_ts);
                let line = RidgeLine {
                    pointer: Pointer { start, distance },
                    measures: *end < LEVELS_BELOW * quantum,
                    quantum: *quantum,
                    width: width.clone(),
                };
                best = Some((energy, line));
            }
        }
    }
    Ok(best.map(|(_, line)| line))
}

/// Where the energy stops to fall behind the first ridge, in steps of so many widths.
fn behind<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    quantum: f64,
    width: &[f64],
    step: f64,
) -> Result<Option<(f64, Vec<f64>)>, SiError> {
    let mut ridge = 0.0_f64;
    let mut lowest: Option<(f64, Vec<f64>)> = None;
    for i in 1..=MOST_STEPS {
        let place = moved(system, width, step * i as f64);
        let energy = energies(pes, system, std::slice::from_ref(&place))?[0];
        if !energy.is_finite() || energy > TOO_HIGH * quantum {
            break;
        }
        match &lowest {
            Some((least, _)) if energy >= *least => break,
            None if energy > ridge - BEHIND * quantum => ridge = ridge.max(energy),
            _ => lowest = Some((energy, place)),
        }
    }
    Ok(lowest.filter(|(energy, _)| *energy < PASS_BELOW * quantum))
}

impl RidgeLine {
    /// The levels of the motion on the line, in hartree above the saddle.
    pub fn levels<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
    ) -> Result<Vec<f64>, SiError> {
        let top = LEVELS_TO * self.quantum;
        let mut line = vec![0.0];
        for side in [1.0, -1.0] {
            for i in 1..=LEVEL_STEPS {
                let place = moved(system, &self.width, side * STEP * i as f64);
                let energy = energies(pes, system, &[place])?[0];
                let ends = !energy.is_finite() || energy > top;
                line.push(if ends { top } else { energy });
                if ends {
                    break;
                }
            }
            line.reverse();
        }
        // The kinetic energy of waves on an even grid, in quanta: a width is `(1/ω)^½`.
        let n = line.len();
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let away = i.abs_diff(j);
                let wave = if away == 0 {
                    PI * PI / 3.0
                } else {
                    let sign = if away % 2 == 0 { 2.0 } else { -2.0 };
                    sign / (away * away) as f64
                };
                h[i * n + j] = 0.5 * self.quantum * wave / (STEP * STEP);
            }
            h[i * n + i] += line[i];
        }
        Ok(linalg::eigh(&h, n)?.0)
    }

    /// How far `ln` of the partition function of these `levels` lies from that of the harmonic
    /// vibration at `beta`.
    pub fn change(&self, levels: &[f64], beta: f64) -> f64 {
        let least = levels.iter().copied().fold(f64::INFINITY, f64::min);
        let sum: f64 = levels.iter().map(|e| (-beta * (e - least)).exp()).sum();
        let harmonic = -0.5 * beta * self.quantum - (-(-beta * self.quantum).exp()).ln_1p();
        sum.ln() - beta * least - harmonic
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PesDeriv;

    const MASS: f64 = 1822.888486;
    const KCAL: f64 = 1.0 / 627.509_474;

    /// A barrier along `x`. Across it two passes at `y = ±0.343` with a ridge of `ridge`, or
    /// one that is harmonic.
    struct Ridge {
        ridge: Option<f64>,
        calls: usize,
    }

    const APART: f64 = 0.343;

    impl Ridge {
        fn curvature(&self) -> f64 {
            8.0 * self.ridge.unwrap_or(3.735 * KCAL) / (APART * APART)
        }

        fn look(&mut self) -> Option<RidgeLine> {
            let hessian = [-1.0e-5, 0.0, 0.0, self.curvature() / MASS];
            look(self, &system(), &hessian).expect("a look")
        }
    }

    /// A hill of 3.5 quanta along `y`, and behind it a floor at `bottom` quanta.
    struct Fall {
        bottom: f64,
    }

    impl Fall {
        const QUANTUM: f64 = 0.01;
    }

    impl Pes for Fall {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let energy = |q: &[f64]| {
                let widths = (q[1] - APART).abs() * (Self::QUANTUM * MASS).sqrt();
                let hill = 3.5 * (1.0 - (-widths * widths / 10.0).exp());
                let floor = (3.5 - self.bottom) / (1.0 + (-8.0 * (widths - 6.0)).exp());
                Self::QUANTUM * (hill - floor)
            };
            PesDeriv {
                energy: xs.chunks_exact(2).map(energy).collect(),
                gradient: None,
                hessian: None,
            }
        }
    }

    fn system() -> ColdSystem<'static> {
        ColdSystem {
            masses: &[MASS; 2],
            x_ts: &[0.0, APART],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        }
    }

    impl Pes for Ridge {
        fn evaluate(&mut self, xs: &[f64], n: usize, _: usize, _: u8) -> PesDeriv {
            self.calls += n;
            let energy = |q: &[f64]| {
                let across = match self.ridge {
                    Some(ridge) => ridge * ((q[1] / APART).powi(2) - 1.0).powi(2),
                    None => 0.5 * self.curvature() * (q[1] - APART).powi(2),
                };
                across - 0.5 * MASS * 1.0e-5 * q[0] * q[0]
            };
            PesDeriv {
                energy: xs.chunks_exact(2).map(energy).collect(),
                gradient: None,
                hessian: None,
            }
        }
    }

    #[test]
    fn a_low_ridge_leads_to_the_place_behind_it() {
        let mut pes = Ridge {
            ridge: Some(3.735 * KCAL),
            calls: 0,
        };
        let line = pes.look().expect("a second pass");
        let width = (pes.curvature() * MASS).powf(-0.25);
        assert!((line.pointer.start[1] + APART).abs() < 0.5 * STEP * width);
        assert!(pes.calls < 40, "{}", pes.calls);

        // Two levels of a quartic double well from a finer grid.
        let levels = line.levels(&mut pes, &system()).expect("levels");
        let [a, b] = [levels[0], levels[1]].map(|level| level / KCAL);
        let exact = two_levels(pes.ridge.expect("a ridge"));
        assert!(
            (a - exact[0]).abs() < 0.01 && (b - exact[1]).abs() < 0.01,
            "{a} {b} {exact:?}"
        );
        let beta = 1.0 / (crate::KB_DEFAULT * 161.4);
        let change = line.change(&levels, beta);
        assert!((4.0..7.0).contains(&change), "{change}");
    }

    #[test]
    fn a_ridge_of_five_to_eight_quanta_leads_to_the_place_behind_it() {
        for quanta in [5.0_f64, 6.5, 8.0] {
            let mut pes = Ridge {
                ridge: Some(8.0 * (quanta / APART).powi(2) / MASS),
                calls: 0,
            };
            let line = pes.look().expect("a second pass");
            let width = (pes.curvature() * MASS).powf(-0.25);
            assert!((line.pointer.start[1] + APART).abs() < 0.5 * FAR_STEP * width);
            assert!(!line.measures && pes.calls < 40, "{}", pes.calls);
        }
    }

    /// By differences on 1200 points, in kcal/mol.
    fn two_levels(ridge: f64) -> [f64; 2] {
        const POINTS: usize = 1200;
        const HALF: f64 = 1.0;
        let h = 2.0 * HALF / POINTS as f64;
        let nodes = |energy: f64| -> usize {
            let (mut before, mut now, mut count) = (0.0, 1.0e-30, 0);
            for i in 1..POINTS {
                let y = -HALF + i as f64 * h;
                let v = ridge * ((y / APART).powi(2) - 1.0).powi(2);
                let next = 2.0 * now - before + 2.0 * MASS * h * h * (v - energy) * now;
                (before, now) = (now, next);
                if before * now < 0.0 {
                    count += 1;
                }
                if now.abs() > 1.0e200 {
                    (before, now) = (before * 1.0e-200, now * 1.0e-200);
                }
            }
            count
        };
        [1, 2].map(|level| {
            let (mut low, mut high) = (0.0, 40.0 * KCAL);
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                if nodes(middle) >= level {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            0.5 * (low + high) / KCAL
        })
    }

    #[test]
    fn a_high_place_behind_a_ridge_is_no_pass() {
        let found = |bottom| {
            let mut fall = Fall { bottom };
            let hessian = [-1.0e-5, 0.0, 0.0, Fall::QUANTUM.powi(2)];
            look(&mut fall, &system(), &hessian)
                .expect("a look")
                .is_some()
        };
        assert!(found(1.0) && !found(3.0));
    }

    #[test]
    fn a_harmonic_vibration_takes_two_energies() {
        let mut pes = Ridge {
            ridge: None,
            calls: 0,
        };
        assert!(pes.look().is_none());
        assert_eq!(pes.calls, 2);
    }
}
