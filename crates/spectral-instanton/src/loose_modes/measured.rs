//! The size of a vibration whose third and fourth derivative at the saddle give none.
//!
//! With its zero-point motion a vibration that softens can have its lowest potential
//! away from the saddle, and the potential of fourth order then holds it nowhere. The
//! real one often does. Energies and slopes at [`PLACES`] places on each side give a
//! potential whose levels are the partition function.

use super::{LooseModes, Mode};
use crate::bend::single::cubic;
use crate::cold::ColdSystem;
use crate::error::SiError;
use crate::linalg;
use crate::pes::{Pes, Phase};
use std::f64::consts::PI;

/// Places on each side of the saddle, a width of the harmonic motion apart.
const PLACES: usize = 3;
/// Widths that the potential goes on beyond the last place.
const BEYOND: f64 = 4.0;
const GRID: usize = 241;
/// Largest part of the thermal density beyond the last places, where the potential is
/// not known.
const UNKNOWN: f64 = 0.05;
const HARTREE_TO_WAVENUMBER: f64 = 219_474.631_363_2;

/// Why the other vibrations have no part of the bar.
pub(crate) enum Missing {
    /// One of them has no size, also not from energies.
    Size(String),
    Other(String),
}

/// The potential along a vibration in its mass-weighted coordinate, over the saddle.
struct Along {
    curvature: f64,
    /// Between two places.
    step: f64,
    /// Energy without the parabola, and its slope, from the lowest place to the highest.
    rest: Vec<(f64, f64)>,
}

impl Along {
    fn end(&self) -> f64 {
        PLACES as f64 * self.step
    }

    /// Slope outwards at the last place of each side.
    fn rise(&self) -> [f64; 2] {
        let own = self.curvature * self.end();
        [own - self.rest[0].1, own + self.rest[2 * PLACES].1]
    }

    /// Beyond the last place it has the slope there and the curvature of the parabola.
    fn at(&self, q: f64) -> f64 {
        let inside = q.clamp(-self.end(), self.end());
        let place = (inside + self.end()) / self.step;
        let i = (place as usize).min(2 * PLACES - 1);
        let rest = cubic(self.rest[i], self.rest[i + 1], self.step, place - i as f64);
        let slope = self.rest[if q < 0.0 { 0 } else { 2 * PLACES }].1;
        0.5 * self.curvature * q * q + rest + slope * (q - inside)
    }

    /// `ln` of the sum over the levels over the harmonic one, with the mean of `volume`,
    /// and the part of the density beyond the last places.
    fn size(&self, beta: f64, volume: impl Fn(f64) -> f64) -> Result<(f64, f64), SiError> {
        let width = self.end() + BEYOND * self.step;
        let spacing = 2.0 * width / (GRID - 1) as f64;
        let at = |i: usize| spacing * i as f64 - width;
        let mut matrix = vec![0.0; GRID * GRID];
        for i in 0..GRID {
            for j in 0..GRID {
                let apart = i.abs_diff(j);
                let sign = if apart % 2 == 0 { 1.0 } else { -1.0 };
                matrix[i * GRID + j] = match apart {
                    0 => PI * PI / 6.0 / spacing.powi(2) + self.at(at(i)),
                    _ => sign / (apart as f64 * spacing).powi(2),
                };
            }
        }
        let (levels, states) = linalg::eigh(&matrix, GRID)?;
        let weights: Vec<f64> = (levels.iter())
            .map(|level| (-beta * (level - levels[0])).exp())
            .collect();
        let sum: f64 = weights.iter().sum();
        let (mut mean, mut beyond) = (0.0, 0.0);
        for i in 0..GRID {
            let density = (weights.iter().enumerate())
                .map(|(k, weight)| weight * states[i * GRID + k].powi(2))
                .sum::<f64>()
                / sum;
            mean += density * volume(at(i)).max(0.0);
            if at(i).abs() > self.end() {
                beyond += density;
            }
        }
        let x = 0.5 * beta * self.curvature.sqrt();
        let harmonic = x + (-(-2.0 * x).exp_m1()).ln();
        Ok((sum.ln() - beta * levels[0] + harmonic + mean.ln(), beyond))
    }
}

impl LooseModes {
    /// [`Self::size_beside`] with both sets of derivatives, where a vibration without a
    /// size gets it from energies. That takes [`PLACES`] gradients on each side.
    pub fn measured_beside<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta: f64,
        slope: &[f64],
        drop: Option<f64>,
    ) -> Result<f64, Missing> {
        let mut known: Vec<([Option<usize>; 2], f64)> = Vec::new();
        let mut without = false;
        let mut part = |own: &Self| {
            own.size_beside_with(beta, slope, drop, &mut |mode| {
                if let Some((_, size)) = known.iter().find(|(at, _)| *at == mode.at) {
                    return Ok(*size);
                }
                let size = self.measured(pes, system, mode, beta);
                without |= size.is_err();
                known.push((mode.at, *size.as_ref().unwrap_or(&f64::NAN)));
                size
            })
        };
        let size = part(self).and_then(|size| match &self.short {
            Some(short) => Ok(size.max(part(short)?)),
            None => Ok(size),
        });
        size.map_err(|error| {
            if without {
                Missing::Size(error.to_string())
            } else {
                Missing::Other(error.to_string())
            }
        })
    }

    fn measured<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        mode: &Mode,
        beta: f64,
    ) -> Result<f64, SiError> {
        let omega = mode.curvature.sqrt();
        let none = |why: &str| {
            let name = omega * HARTREE_TO_WAVENUMBER;
            SiError::runtime(format!("the vibration of {name:.0} cm-1 {why}"))
        };
        let (Some(k), None) = (mode.at[0], &mode.plane) else {
            return Err(none(
                "is one of a pair with the same frequency, which is not measured",
            ));
        };
        let step = (0.5 / (omega * (0.5 * beta * omega).tanh())).sqrt();
        pes.set_phase(Phase::Saddle);
        let mut rest = Vec::with_capacity(2 * PLACES + 1);
        for i in 0..=2 * PLACES {
            let q = step * (i as f64 - PLACES as f64);
            rest.push(if i == PLACES {
                (0.0, 0.0)
            } else {
                self.beside_parabola(pes, system, k, q)
                    .map_err(|error| none(&format!("has no size: {error}")))?
            });
        }
        let along = Along {
            curvature: mode.curvature,
            step,
            rest,
        };
        if !along.rise().iter().all(|rise| *rise > 0.0) {
            return Err(none(
                "is not held: the potential falls three widths of its motion from the saddle",
            ));
        }
        let (size, beyond) = along.size(beta, |q| mode.volume.at(q))?;
        if !(size.is_finite() && beyond <= UNKNOWN) {
            return Err(none(
                "is hardly held: it reaches beyond three widths of its harmonic motion",
            ));
        }
        Ok(size)
    }

    /// Energy and slope at `q` along the vibration `k` without the parabola. The other
    /// vibrations are relaxed there as in the fourth derivative: a force that grows with
    /// `q²` takes `g²/2λ` off.
    fn beside_parabola<P: Pes>(
        &self,
        pes: &mut P,
        system: &ColdSystem<'_>,
        k: usize,
        q: f64,
    ) -> Result<(f64, f64), SiError> {
        let moved: Vec<f64> = (system.x_ts.iter().zip(&self.all.vectors[k]).zip(&self.root))
            .map(|((x, v), root)| x + q * v / root)
            .collect();
        let (energy, gradient) = pes.settled(&moved)?;
        let force = |vector: &Vec<f64>| -> f64 {
            let terms = vector.iter().zip(&gradient).zip(&self.root);
            terms.map(|((v, g), root)| v * g / root).sum()
        };
        let relaxed: f64 = (self.all.values.iter().zip(&self.all.vectors).enumerate())
            .filter(|(l, _)| *l != k)
            .map(|(_, (value, vector))| 0.5 * force(vector).powi(2) / value)
            .sum();
        let own = self.all.values[k] * q;
        let rest = (
            energy - system.e_ts - relaxed - 0.5 * own * q,
            force(&self.all.vectors[k]) - 4.0 * relaxed / q - own,
        );
        if rest.0.is_finite() && rest.1.is_finite() {
            Ok(rest)
        } else {
            Err(SiError::runtime("an energy is not finite"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Volume;
    use super::*;
    use crate::cbe::saddle_modes;
    use crate::pes::PesDeriv;
    use crate::spectral::ExternalMotion;

    /// `-ω²x²/2 + λy²/2 + f y⁴ + h y⁶ + Λw²/2 + k y² w/2`.
    #[derive(Clone, Copy)]
    struct Softens {
        f: f64,
        h: f64,
        k: f64,
        noise: f64,
        gradients: usize,
    }

    const BARRIER: f64 = 3.6e-5;
    /// That of 0.02 hartree/bohr² for a proton.
    const SOFT: f64 = 1.1e-5;
    const STIFF: f64 = 3e-4;
    const BETA: f64 = 2105.2;

    impl Pes for Softens {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            let (x, y, w) = (xs[0], xs[1], xs[2]);
            self.gradients += usize::from(deriv == 1);
            let noise = self.noise * (1e3 * (x + 1.7 * y)).sin();
            PesDeriv {
                energy: vec![
                    -0.5 * BARRIER * x * x
                        + 0.5 * SOFT * y * y
                        + self.f * y.powi(4)
                        + self.h * y.powi(6)
                        + 0.5 * STIFF * w * w
                        + 0.5 * self.k * y * y * w,
                ],
                gradient: Some(vec![
                    -BARRIER * x,
                    SOFT * y
                        + 4.0 * self.f * y.powi(3)
                        + 6.0 * self.h * y.powi(5)
                        + self.k * y * w
                        + noise,
                    STIFF * w + 0.5 * self.k * y * y,
                ]),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let own = SOFT + 12.0 * self.f * x[1].powi(2) + 30.0 * self.h * x[1].powi(4);
            let mixed = self.k * x[1];
            Ok(vec![
                -BARRIER * v[0],
                (own + self.k * x[2]) * v[1] + mixed * v[2],
                mixed * v[1] + STIFF * v[2],
            ])
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            (self.noise != 0.0).then(|| self.product(x, v)).transpose()
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    const HELD: Softens = Softens {
        f: -9.03e-9,
        h: 7.43e-12,
        k: 0.0,
        noise: 0.0,
        gradients: 0,
    };

    const SYSTEM: ColdSystem<'_> = ColdSystem {
        masses: &[1.0; 3],
        x_ts: &[0.0; 3],
        e_ts: 0.0,
        molecule: false,
        periodic: false,
    };

    fn modes(pes: &mut Softens) -> LooseModes {
        let modes = saddle_modes(pes, SYSTEM.x_ts, SYSTEM.masses, ExternalMotion::None);
        let own = LooseModes::new(pes, &SYSTEM, &modes.expect("modes")).expect("derivatives");
        pes.gradients = 0;
        own
    }

    /// Beside an integral over the stiff mode, which does not take the soft one.
    fn size(own: &LooseModes, pes: &mut Softens) -> Result<f64, Missing> {
        own.measured_beside(pes, &SYSTEM, BETA, &[0.0, 0.0, 1.0], None)
    }

    #[test]
    fn a_vibration_that_softens_at_the_saddle_gets_its_size_from_energies() {
        // From the levels of the whole potential on a wide grid.
        for (h, exact, off) in [(7.43e-12, 0.5738, 0.05), (1.5e-11, 0.0113, 0.1)] {
            let mut pes = Softens { h, ..HELD };
            let own = modes(&mut pes);
            assert!(own.size_beside(BETA, &[0.0, 0.0, 1.0], None).is_err());
            let found = size(&own, &mut pes).ok().expect("a size");
            assert!((found - exact).abs() < off, "{found} {exact}");
            assert_eq!(pes.gradients, 6);
        }
    }

    #[test]
    fn a_vibration_that_nothing_holds_has_no_size_and_is_named() {
        let mut pes = Softens { h: 0.0, ..HELD };
        let own = modes(&mut pes);
        let Err(Missing::Size(reason)) = size(&own, &mut pes) else {
            panic!("a size");
        };
        assert!(reason.contains("728 cm-1 is not held"), "{reason}");
        let mut pes = Softens {
            f: f64::NAN,
            ..HELD
        };
        assert!(matches!(size(&own, &mut pes), Err(Missing::Size(_))));

        let mut pair = own.clone();
        pair.modes[0].plane = Some(super::super::Plane {
            ripple: 0.0,
            start: 0.0,
            volume: Volume(Vec::new()),
        });
        pes.gradients = 0;
        assert!(matches!(size(&pair, &mut pes), Err(Missing::Size(_))));
        assert_eq!(pes.gradients, 0);
    }

    #[test]
    fn the_other_vibrations_are_relaxed_at_each_place() {
        let k = 1.5e-6;
        let mut bent = Softens { k, ..HELD };
        let mut straight = Softens {
            f: HELD.f - k * k / (8.0 * STIFF),
            ..HELD
        };
        let (own, other) = (modes(&mut bent), modes(&mut straight));
        let sizes = [size(&own, &mut bent), size(&other, &mut straight)];
        let [bent, straight] = sizes.map(|size| size.ok().expect("a size"));
        assert!((bent - straight).abs() < 1e-6, "{bent} {straight}");
        let without = size(&modes(&mut HELD.clone()), &mut HELD.clone());
        assert!(bent > 0.1 + without.ok().expect("a size"));
    }

    #[test]
    fn a_surface_with_noise_is_measured_once() {
        let mut pes = Softens {
            noise: 1e-9,
            ..HELD
        };
        let own = modes(&mut pes);
        assert!(own.short.is_some());
        size(&own, &mut pes).ok().expect("a size");
        assert_eq!(pes.gradients, 6);
    }

    #[test]
    fn the_rotations_count_over_the_whole_motion() {
        let mut pes = Softens {
            f: 0.0,
            h: 0.0,
            ..HELD
        };
        let own = modes(&mut pes);
        let mut mode = own.modes[0].clone();
        let omega = SOFT.sqrt();
        let square = 0.5 / (omega * (0.5 * BETA * omega).tanh());
        let part = 0.1 / square.sqrt();
        mode.volume = Volume(vec![part, 0.0, 0.0, part]);
        let found = own
            .measured(&mut pes, &SYSTEM, &mode, BETA)
            .expect("a size");
        assert!((found - 1.01_f64.ln()).abs() < 1e-6, "{found}");
    }
}
