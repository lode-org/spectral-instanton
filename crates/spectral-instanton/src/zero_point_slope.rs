//! What the slope of the zero-point energy at the saddle leaves open in the uniform rate.
//!
//! The frequencies of the vibrations across the path change along it, so their free energy
//! has a slope `F` at the saddle. It moves the top of the barrier, and the new top is higher
//! by `F²/2Ω²` at any sign of `F`. The formula of [`crate::uniform_rate`] expands about the
//! saddle and has no term for that:
//!
//! ```text
//! F = ½ Σ_i V‴_sii coth(βω_i/2)/(2ω_i),    change of ln κ = -β F²/(2Ω²).
//! ```
//!
//! The rate does not get this change. On models with vibrations that become softer along the
//! path it took most of the error away. On others that become stiffer it made a good rate
//! worse, because the formula has an error of the other sign there.
//!
//! `V‴_sii` is a second difference of the gradient along each vibration. Noise in the
//! forces would only add to `F²`, so its own share is taken off, and what it leaves open is
//! the error of the change.
//!
//! The integral over a soft bend lets the path follow every place of the bend, so it has the
//! share of the bend in `F` already. A run that integrates the bend leaves that pair out of
//! `F`. On models of an atom and a rotor, where only the bend changes along the path, the
//! change with it was up to 1.6 and the rates were right without it.

use std::f64::consts::PI;

use crate::bend::Pair;
use crate::cbe::SaddleModes;
use crate::cold::{system_motion, ColdSystem};
use crate::error::SiError;
use crate::pes::{Pes, Phase};
use crate::spectral::ExternalMotion;

/// Action of a step over `ħ`, `π ω s²`. On H + CH4 the change is within 1 % of its limit
/// here, and 6 % too large with a step of 0.25.
const STEP: f64 = 0.01;
/// The shorter of the two steps with measured forces, where noise grows with `1/s²`.
const LONGER_STEP: f64 = 0.04;
/// Standard deviations of the slope in the error.
const DEVIATIONS: f64 = 2.0;
/// Median of the size of a normal variable, in standard deviations.
const MEDIAN: f64 = 0.6745;
/// Sum of the squares of the weights of a fourth difference.
const FOURTH: f64 = 70.0;

struct Vibration {
    omega: f64,
    /// Third derivative, once along the path and twice along the vibration.
    pull: f64,
    /// Its error by the noise of the forces, another one for each vibration.
    noise: f64,
}

/// The vibrations across the path at the saddle.
pub(crate) struct ZeroPointSlope {
    /// `Ω²` of the barrier.
    barrier: f64,
    vibrations: Vec<Vibration>,
    /// The pairs of `vibrations` that an integral over the bend can take, the softest first.
    bends: Vec<([usize; 2], Pair)>,
}

/// A change of `ln κ`, never positive, with its error by the noise of the forces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Change {
    pub ln_kappa: f64,
    pub numerical: f64,
}

impl Change {
    pub fn size(&self) -> f64 {
        self.ln_kappa.abs() + self.numerical
    }
}

impl ZeroPointSlope {
    /// Takes one gradient and two for each vibration, or four where the derivatives of the
    /// surface have an error of their own.
    pub fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        modes: &SaddleModes,
    ) -> Result<Self, SiError> {
        pes.set_phase(Phase::Saddle);
        let unstable = (0..modes.values.len())
            .min_by(|&i, &j| modes.values[i].total_cmp(&modes.values[j]))
            .filter(|&i| modes.values[i] < 0.0)
            .ok_or_else(|| SiError::runtime("the saddle has no unstable mode"))?;
        let mut out = Self {
            barrier: -modes.values[unstable],
            vibrations: Vec::new(),
            bends: Vec::new(),
        };
        let across: Vec<usize> = (0..modes.values.len())
            .filter(|&k| modes.values[k] > 0.0)
            .collect();
        if across.is_empty() {
            return Ok(out);
        }
        if system_motion(system)? == (ExternalMotion::Molecule { linear: false }) {
            let values: Vec<f64> = across.iter().map(|&k| modes.values[k]).collect();
            let vectors: Vec<&[f64]> = across.iter().map(|&k| &modes.vectors[k][..]).collect();
            out.bends = Pair::at_saddle(&values, &vectors);
        }
        let root: Vec<f64> = system.masses.iter().map(|mass| mass.sqrt()).collect();
        let ahead: Vec<f64> = (modes.vectors[unstable].iter().zip(&root))
            .map(|(v, root)| v / root)
            .collect();
        // A failed answer shows that the products are measured, and only forces enter below.
        let noisy = !matches!(pes.independent_product(system.x_ts, &ahead), Ok(None));
        let rest = pes.settled(system.x_ts)?.1;
        let mut both = |k: usize, step: f64| -> Result<Vec<f64>, SiError> {
            let mut at = |step: f64| {
                let moved = system.x_ts.iter().zip(&modes.vectors[k]).zip(&root);
                let moved: Vec<f64> = moved.map(|((x, v), root)| x + step * v / root).collect();
                Ok::<_, SiError>(pes.settled(&moved)?.1)
            };
            let (plus, minus) = (at(step)?, at(-step)?);
            Ok(plus.iter().zip(&minus).map(|(a, b)| a + b).collect())
        };
        let along = |sum: &[f64]| -> f64 { sum.iter().zip(&ahead).map(|(g, v)| g * v).sum() };
        // Fourth differences of every component of the forces. They have little but noise.
        let mut fourth = Vec::new();
        for &k in &across {
            let omega = modes.values[k].sqrt();
            let square = if noisy { LONGER_STEP } else { STEP } / (PI * omega);
            let near = both(k, square.sqrt())?;
            let pull = if noisy {
                // The force at the saddle, whose error all vibrations would share, drops out.
                let far = both(k, 2.0 * square.sqrt())?;
                let parts = near.iter().zip(&far).zip(&rest);
                fourth.extend(parts.map(|((near, far), rest)| far - 4.0 * near + 6.0 * rest));
                (along(&far) - along(&near)) / (3.0 * square)
            } else {
                (along(&near) - 2.0 * along(&rest)) / square
            };
            out.vibrations.push(Vibration {
                omega,
                pull,
                noise: 2.0 / (3.0 * square),
            });
        }
        let of_force = typical(fourth) / FOURTH.sqrt();
        let of_slope = of_force * ahead.iter().map(|v| v * v).sum::<f64>().sqrt();
        for vibration in &mut out.vibrations {
            vibration.noise *= of_slope;
        }
        Ok(out)
    }

    pub fn change(&self, beta: f64) -> Result<Change, SiError> {
        self.change_without(beta, &[])
    }

    /// [`Self::change`] of a rate that is integrated over the bend, for each pair that can be
    /// the bend.
    pub fn beside_bend(&self, beta: f64) -> Vec<(Pair, Result<Change, SiError>)> {
        let bends = self.bends.iter();
        bends
            .map(|(modes, pair)| (pair.clone(), self.change_without(beta, modes)))
            .collect()
    }

    fn change_without(&self, beta: f64, left_out: &[usize]) -> Result<Change, SiError> {
        let (mut slope, mut square) = (0.0, 0.0);
        let vibrations = self.vibrations.iter().enumerate();
        for (_, vibration) in vibrations.filter(|(i, _)| !left_out.contains(i)) {
            let Vibration { omega, pull, noise } = vibration;
            // Half of the mean square of the vibration.
            let half = 0.25 / (omega * (0.5 * beta * omega).tanh());
            slope += pull * half;
            square += (noise * half).powi(2);
        }
        let scale = 0.5 * beta / self.barrier;
        let out = Change {
            ln_kappa: -scale * (slope * slope - square).max(0.0),
            numerical: scale * (DEVIATIONS * 2.0 * slope.abs() * square.sqrt() + square),
        };
        if out.size().is_finite() {
            Ok(out)
        } else {
            Err(SiError::runtime(
                "the slope of the zero-point energy at the saddle is not finite",
            ))
        }
    }
}

/// Standard deviation of values that are normal but for a few.
fn typical(mut values: Vec<f64>) -> f64 {
    // A component that symmetry keeps at zero has no noise to show.
    values.retain(|value| *value != 0.0);
    values.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let middle = values.get(values.len() / 2);
    middle.map_or(0.0, |value| value.abs() / MEDIAN)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbe::saddle_modes;
    use crate::pes::PesDeriv;
    use crate::spectral::ExternalMotion;
    use crate::DirectionalProduct;

    /// `-½ b x² + Σ ½ (k_i + c_i x) y_i²`, with noise of a normal kind in the forces.
    struct Valley {
        barrier: f64,
        springs: Vec<[f64; 2]>,
        noise: f64,
        calls: usize,
        state: u64,
    }

    impl Valley {
        fn new(springs: &[[f64; 2]], noise: f64, seed: u64) -> Self {
            Self {
                barrier: 4.0e-5 * MASS,
                springs: springs.iter().map(|s| s.map(|s| s * MASS)).collect(),
                noise,
                calls: 0,
                state: seed,
            }
        }

        fn gradient(&self, x: &[f64]) -> Vec<f64> {
            let across = self.springs.iter().zip(&x[1..]);
            let push: f64 = across.map(|([_, c], y)| 0.5 * c * y * y).sum();
            let across = self.springs.iter().zip(&x[1..]);
            [push - self.barrier * x[0]]
                .into_iter()
                .chain(across.map(|([k, c], y)| (k + c * x[0]) * y))
                .collect()
        }

        fn normal(&mut self) -> f64 {
            let mut uniform = || {
                self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
            };
            let (a, b) = (1.0 - uniform(), uniform());
            (-2.0 * a.ln()).sqrt() * (2.0 * PI * b).cos()
        }
    }

    impl Pes for Valley {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            self.calls += 1;
            let mut gradient = self.gradient(xs);
            for value in &mut gradient {
                *value += self.noise * self.normal();
            }
            PesDeriv {
                energy: vec![0.0],
                gradient: Some(gradient),
                hessian: None,
            }
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let moved = |sign: f64| -> Vec<f64> {
                let at: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + sign * v).collect();
                self.gradient(&at)
            };
            let (plus, minus) = (moved(1.0), moved(-1.0));
            Ok(DirectionalProduct {
                value: plus
                    .iter()
                    .zip(&minus)
                    .map(|(a, b)| 0.5 * (a - b))
                    .collect(),
                cubic: Vec::new(),
                quartic: Vec::new(),
                ops: 1,
                scale: 1.0,
            })
        }

        fn independent_product(
            &mut self,
            _: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            Ok((self.noise > 0.0).then(|| v.to_vec()))
        }
    }

    const MASS: f64 = 1_837.0;
    const BETA: f64 = 1_052.6;
    const SPRINGS: [[f64; 2]; 4] = [
        [1.6e-5, -4.0e-5],
        [1.6e-5, -4.0e-5],
        [2.5e-5, 2.0e-5],
        [6.0e-5, -6.0e-5],
    ];

    fn of(surface: &mut Valley) -> ZeroPointSlope {
        let masses = vec![MASS; surface.springs.len() + 1];
        let x_ts = vec![0.0; masses.len()];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let motion = ExternalMotion::None;
        let modes = saddle_modes(surface, &x_ts, &masses, motion).expect("modes");
        ZeroPointSlope::new(surface, &system, &modes).expect("derivatives")
    }

    /// In mass-weighted coordinates a derivative by `x` is smaller by the root of the mass.
    fn exact(springs: &[[f64; 2]]) -> f64 {
        let slope: f64 = (springs.iter())
            .map(|[k, c]| 0.25 * c / (MASS.sqrt() * k.sqrt() * (0.5 * BETA * k.sqrt()).tanh()))
            .sum();
        -0.5 * BETA * slope * slope / 4.0e-5
    }

    #[test]
    fn the_top_of_the_barrier_rises_whether_the_vibrations_soften_or_stiffen() {
        let turned = SPRINGS.map(|[k, c]| [k, -c]);
        for springs in [SPRINGS, turned] {
            let mut surface = Valley::new(&springs, 0.0, 1);
            let change = of(&mut surface).change(BETA).expect("a change");
            let exact = exact(&springs);
            println!("{change:?} {exact}");
            assert!(exact < -0.01);
            assert!((change.ln_kappa / exact - 1.0).abs() < 1e-9, "{change:?}");
            assert_eq!(change.numerical, 0.0);
            assert_eq!(surface.calls, 1 + 2 * springs.len());
        }
        let mut straight = Valley::new(&SPRINGS.map(|[k, _]| [k, 0.0]), 0.0, 1);
        assert!(of(&mut straight).change(BETA).expect("a change").size() < 1e-12);
    }

    #[test]
    fn a_pair_of_vibrations_can_be_left_out_and_takes_only_its_own_share_away() {
        let mut surface = Valley::new(&SPRINGS, 0.0, 1);
        let top = of(&mut surface);
        let change = top.change_without(BETA, &[0, 1]).expect("a change");
        let others = exact(&SPRINGS[2..]);
        assert!((change.ln_kappa / others - 1.0).abs() < 1e-9, "{change:?}");
        assert!(top.change(BETA).expect("a change").size() > 2.0 * change.size());
        // Only a free molecule has an integral over the bend.
        assert!(top.beside_bend(BETA).is_empty());
    }

    #[test]
    fn noise_of_the_forces_adds_nothing_to_the_change_and_is_its_error() {
        const DRAWS: usize = 200;
        let straight = SPRINGS.map(|[k, _]| [k, 0.0]);
        for (springs, noise) in [(SPRINGS, 1e-5), (SPRINGS, 5e-5), (straight, 1e-5)] {
            let exact = exact(&springs);
            let (mut mean, mut held) = (0.0, 0);
            for seed in 0..DRAWS as u64 {
                let mut surface = Valley::new(&springs, noise, 1_000 * seed);
                let change = of(&mut surface).change(BETA).expect("a change");
                assert_eq!(surface.calls, 1 + 4 * springs.len());
                mean += change.ln_kappa / DRAWS as f64;
                held += usize::from((change.ln_kappa - exact).abs() <= change.numerical);
            }
            println!("{noise:e}: {mean} for {exact}, {held} of {DRAWS} within the error");
            assert!(held >= DRAWS * 9 / 10);
            assert!((mean - exact).abs() < 0.02, "{mean}");
        }
    }
}
