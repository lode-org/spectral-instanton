//! What a mode across the path that is softer than the barrier does to the
//! uniform rate, as a part of its error bar.
//!
//! The formula of [`crate::uniform_rate`] keeps such a mode harmonic twice. Its
//! partition function at the saddle is that of the parabola, and the path is
//! relaxed in it without a limit. A soft bend has a potential of its own over
//! the width that the temperature gives it: near a straight shape it is quartic,
//! and the volume of the rotations grows along it. Two sizes follow, and neither
//! needs a fitted factor.
//!
//! 1. `|ln ∫ J e^{-βV} dq / ∫ e^{-βλq²/2} dq|` over the mode, with the third and
//!    fourth derivative of `V` at the saddle. The other modes are relaxed, which
//!    takes `3 Σ V‴²/λ` off the fourth one. `J` is the volume of the rotations.
//! 2. The change of the uniform rate at the crossover when the mode does not
//!    follow the path. A path `a cos ντ` along the unstable mode `F` has the
//!    quartic part `v a⁴ β/64`, of which each mode takes
//!    `V‴_FFk² (2/λ_k + 1/(λ_k + 4ν²))` away, and `A = 4 β_c ω⁴/v`.
//!
//! A mode in its ground state has no classical width. Each size carries the factor
//! `x / sinh x`, `x = βω/2`, which leaves out its zero-point part.
//!
//! The derivatives are differences of two gradients along each mode and two along
//! the path. A harmonic mode that does not couple to the path gives zero.

use std::f64::consts::PI;

use crate::cbe::SaddleModes;
use crate::cold::{system_motion, ColdSystem};
use crate::error::SiError;
use crate::pes::{Pes, Phase};
use crate::soft_mode::ln_erfcx;
use crate::spectral::{principal_inertia, ExternalMotion};

/// Action of a step over `ħ`, `π ω s²`.
const STEP: f64 = 0.25;
/// Relative difference of the curvatures of a degenerate pair.
const PAIR: f64 = 1e-3;
/// Energy over `kT` where the integral over a mode ends.
const TOP: f64 = 14.0;
/// Thermal widths of the harmonic mode where it ends at the latest.
const WIDEST: f64 = 12.0;
const POINTS: usize = 2000;
/// The uniform formula is the limit from the side above the crossover there.
const NEXT_TO_CROSSOVER: f64 = 1.0 - 1e-6;
/// Largest `1/A` that is the rounding of a mode that does not follow the path.
const UNCOUPLED: f64 = 1e-6;
const NOT_FINITE: &str = "the integral over the potential of a soft mode is not finite";

#[derive(Clone, Debug)]
struct Mode {
    curvature: f64,
    cubic: f64,
    quartic: f64,
    /// What the mode takes off the quartic part of the path.
    taken: f64,
    /// Both modes of the bend of a linear molecule, about its axis.
    radial: bool,
    volume: Volume,
}

/// Modes softer than the barrier at a saddle.
#[derive(Clone, Debug)]
pub(crate) struct LooseModes {
    beta_c: f64,
    omega: f64,
    /// `v` of the path with every mode relaxed.
    quartic: f64,
    modes: Vec<Mode>,
}

/// Inertia over its moments at the saddle, `1 + q S`, linear along a mode.
#[derive(Clone, Debug)]
struct Volume(Vec<f64>);

impl Volume {
    fn at(&self, q: f64) -> f64 {
        let s = &self.0;
        let cell = |i: usize, n: usize| q * s[i] + if i % (n + 1) == 0 { 1.0 } else { 0.0 };
        match s.len() {
            4 => cell(0, 2) * cell(3, 2) - cell(1, 2) * cell(2, 2),
            9 => {
                let m: Vec<f64> = (0..9).map(|i| cell(i, 3)).collect();
                m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
                    + m[2] * (m[3] * m[7] - m[4] * m[6])
            }
            _ => 1.0,
        }
    }
}

/// `S` of every mode of a free molecule, and nothing for another system.
fn volumes(
    system: &ColdSystem<'_>,
    motion: ExternalMotion,
    modes: &SaddleModes,
) -> Result<Vec<Volume>, SiError> {
    if !matches!(motion, ExternalMotion::Molecule { .. }) || system.masses.len() == 3 {
        return Ok(vec![Volume(Vec::new()); modes.values.len()]);
    }
    let inertia = principal_inertia(system.x_ts, system.masses)?;
    let kept: Vec<usize> = (0..3)
        .filter(|&axis| inertia.moments[axis] > inertia.floor)
        .collect();
    let total: f64 = system.masses.iter().step_by(3).sum();
    let centre = [0, 1, 2].map(|c| {
        let weighted = system.x_ts.iter().zip(system.masses).skip(c).step_by(3);
        weighted.map(|(x, mass)| x * mass).sum::<f64>() / total
    });
    let arm = |i: usize| (system.x_ts[i] - centre[i % 3]) * system.masses[i].sqrt();
    let on = |axis: usize, atom: usize, v: &dyn Fn(usize) -> f64| -> f64 {
        (0..3)
            .map(|c| inertia.axes[axis][c] * v(3 * atom + c))
            .sum()
    };
    let along = |vector: &Vec<f64>| {
        let v = |i: usize| vector[i];
        let mut slope = Vec::with_capacity(kept.len() * kept.len());
        for &a in &kept {
            for &b in &kept {
                let whole = if a == b {
                    (0..vector.len()).map(|i| arm(i) * v(i)).sum()
                } else {
                    0.0
                };
                let shared: f64 = (0..vector.len() / 3)
                    .map(|n| on(a, n, &arm) * on(b, n, &v) + on(a, n, &v) * on(b, n, &arm))
                    .sum();
                let size = (inertia.moments[a] * inertia.moments[b]).sqrt();
                slope.push((whole - 0.5 * shared) / size);
            }
        }
        Volume(slope)
    };
    Ok(modes.vectors.iter().map(along).collect())
}

impl LooseModes {
    /// Derivatives along the `modes` at the saddle. It takes two gradients for each
    /// mode softer than the barrier and two along the path, and none where every
    /// mode is stiffer.
    pub fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        modes: &SaddleModes,
    ) -> Result<Self, SiError> {
        pes.set_phase(Phase::Saddle);
        let motion = system_motion(system)?;
        let values = &modes.values;
        let unstable = (0..values.len())
            .min_by(|&i, &j| values[i].total_cmp(&values[j]))
            .filter(|&i| values[i] < 0.0)
            .ok_or_else(|| SiError::runtime("the saddle has no unstable mode"))?;
        let barrier = -values[unstable];
        let omega = barrier.sqrt();
        let mut out = Self {
            beta_c: 2.0 * PI / omega,
            omega,
            quartic: 0.0,
            modes: Vec::new(),
        };
        let mut loose: Vec<usize> = (0..values.len())
            .filter(|&k| values[k] > 0.0 && values[k] < barrier)
            .collect();
        if loose.is_empty() {
            return Ok(out);
        }
        loose.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        let root: Vec<f64> = system.masses.iter().map(|mass| mass.sqrt()).collect();
        // Second difference of the gradient along `k` in every mode, and the
        // fourth derivative along it.
        let mut along = |k: usize| -> Result<(Vec<f64>, f64), SiError> {
            let step = (STEP / (PI * values[k].abs().sqrt())).sqrt();
            let mut gradient = |sign: f64| -> Result<Vec<f64>, SiError> {
                let moved: Vec<f64> = (system.x_ts.iter().zip(&modes.vectors[k]).zip(&root))
                    .map(|((x, v), root)| x + sign * step * v / root)
                    .collect();
                let (_, slope) = pes.settled(&moved)?;
                Ok((modes.vectors.iter())
                    .map(|vector| {
                        let terms = vector.iter().zip(&slope).zip(&root);
                        terms.map(|((v, g), root)| v * g / root).sum()
                    })
                    .collect())
            };
            let (plus, minus) = (gradient(1.0)?, gradient(-1.0)?);
            let second = (plus.iter().zip(&minus))
                .map(|(plus, minus)| (plus + minus) / (step * step))
                .collect();
            let slope = (plus[k] - minus[k]) / (2.0 * step);
            Ok((second, 6.0 * (slope - values[k]) / (step * step)))
        };
        let (pull, whole) = along(unstable)?;
        let taken =
            |k: usize| pull[k].powi(2) * (2.0 / values[k] + 1.0 / (values[k] + 4.0 * barrier));
        out.quartic = whole - (0..values.len()).map(taken).sum::<f64>();
        let volumes = volumes(system, motion, modes)?;
        let linear = motion == ExternalMotion::Molecule { linear: true };
        let same = |i: usize, j: usize| (values[i] - values[j]).abs() < PAIR * values[i];
        let mut place = 0;
        while place < loose.len() {
            let k = loose[place];
            let partner = (0..values.len()).any(|j| j != k && same(k, j));
            let radial = linear && partner;
            let (second, own) = along(k)?;
            let relaxed: f64 = (0..values.len())
                .filter(|&l| l != k)
                .map(|l| second[l].powi(2) / values[l])
                .sum();
            out.modes.push(Mode {
                curvature: values[k],
                cubic: second[k],
                quartic: own - 3.0 * relaxed,
                taken: taken(k),
                radial,
                volume: volumes[k].clone(),
            });
            place += if radial { 2 } else { 1 };
        }
        Ok(out)
    }

    /// The part of the bar of `ln κ` at `beta`. A rate with the integral over a bend
    /// needs it too: `h` of the orbits has a part of what that integral takes off.
    pub fn size(&self, beta: f64) -> Result<f64, SiError> {
        let ratio = (beta / self.beta_c).min(NEXT_TO_CROSSOVER);
        let inverse = |quartic: f64| quartic / (4.0 * self.beta_c * self.omega.powi(4));
        let mut sum = 0.0;
        for mode in &self.modes {
            let mut size = mode.shift(beta).abs();
            if inverse(mode.taken) > UNCOUPLED {
                if inverse(self.quartic) <= UNCOUPLED {
                    return Err(SiError::runtime(
                        "a soft mode that follows the path takes the whole quartic part of the \
                         barrier away",
                    ));
                }
                let change = self.at_top(ratio, self.quartic)?
                    - self.at_top(ratio, self.quartic + mode.taken)?;
                size += change.abs();
            }
            sum += without_zero_point(size, beta, mode);
        }
        if sum.is_finite() {
            Ok(sum)
        } else {
            Err(SiError::runtime(NOT_FINITE))
        }
    }

    /// Size 1 alone: what the potential of the modes and the rotations along them do
    /// to a rate without tunnelling.
    pub fn at_saddle(&self, beta: f64) -> Result<f64, SiError> {
        let part = |mode: &Mode| without_zero_point(mode.shift(beta).abs(), beta, mode);
        let sum: f64 = self.modes.iter().map(part).sum();
        if sum.is_finite() {
            Ok(sum)
        } else {
            Err(SiError::runtime(NOT_FINITE))
        }
    }

    /// `ln κ` of the quartic barrier along the path at and above the crossover.
    fn at_top(&self, ratio: f64, quartic: f64) -> Result<f64, SiError> {
        let a = 4.0 * self.beta_c * self.omega.powi(4) / quartic;
        let phi = (1.0 - ratio) * (a / ratio).sqrt();
        let pair = PI * ratio / (PI * ratio).sin() * PI.sqrt() * phi;
        Ok(pair.ln() + ln_erfcx(phi)?)
    }
}

/// `size` by `x / sinh x` of the mode.
fn without_zero_point(size: f64, beta: f64, mode: &Mode) -> f64 {
    let x = 0.5 * beta * mode.curvature.sqrt();
    size * x / x.sinh()
}

impl Mode {
    /// `ln` of the integral over the mode over that of its parabola.
    fn shift(&self, beta: f64) -> f64 {
        if self.radial {
            return self.side(beta, 0.0, |x| x).ln();
        }
        let width = (beta * self.curvature).sqrt();
        let both: f64 = [1.0, -1.0]
            .iter()
            .map(|sign| {
                self.side(beta, sign * self.cubic, |x| {
                    self.volume.at(sign * x / width).max(0.0)
                })
            })
            .sum();
        (both / (2.0 * PI).sqrt()).ln()
    }

    /// `∫ weight e^{-βV}` over one side of the mode, in thermal widths. It ends
    /// [`TOP`] above the saddle, or at the top of a potential that then falls for
    /// good: the molecule leaves the saddle there.
    fn side(&self, beta: f64, cubic: f64, weight: impl Fn(f64) -> f64) -> f64 {
        let thermal = beta * self.curvature;
        let third = beta * cubic / thermal.powf(1.5) / 6.0;
        let fourth = beta * self.quartic / (thermal * thermal) / 24.0;
        let energy = |x: f64| x * x * (0.5 + x * (third + x * fourth));
        // Narrow steps at the start, where a stiff quartic part ends the mode.
        let at = |i: usize| WIDEST * (i as f64 / POINTS as f64).powi(2);
        let levels: Vec<f64> = (0..=POINTS).map(|i| energy(at(i))).collect();
        let end = (levels.iter().position(|&level| level > TOP)).unwrap_or_else(|| {
            let highest = |a: &usize, b: &usize| levels[*a].total_cmp(&levels[*b]);
            (0..=POINTS).max_by(highest).unwrap_or(POINTS)
        });
        let value = |i: usize| weight(at(i)) * (-levels[i]).exp();
        (0..end)
            .map(|i| 0.5 * (value(i) + value(i + 1)) * (at(i + 1) - at(i)))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbe::saddle_modes;
    use crate::pes::PesDeriv;
    use crate::soft_mode::erfcx;
    use crate::spectral::projection_basis;

    /// `-ω²x²/2 + q x⁴/24 + λy²/2 + c y⁴/24 + k x² y/2`.
    #[derive(Clone, Copy)]
    struct Plane {
        omega: f64,
        q: f64,
        lambda: f64,
        c: f64,
        k: f64,
        gradients: usize,
    }

    impl Pes for Plane {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, deriv: u8) -> PesDeriv {
            let (x, y) = (xs[0], xs[1]);
            let barrier = self.omega * self.omega;
            self.gradients += usize::from(deriv == 1);
            PesDeriv {
                energy: vec![
                    -0.5 * barrier * x * x
                        + self.q * x.powi(4) / 24.0
                        + 0.5 * self.lambda * y * y
                        + self.c * y.powi(4) / 24.0
                        + 0.5 * self.k * x * x * y,
                ],
                gradient: Some(vec![
                    -barrier * x + self.q * x.powi(3) / 6.0 + self.k * x * y,
                    self.lambda * y + self.c * y.powi(3) / 6.0 + 0.5 * self.k * x * x,
                ]),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            let along = -self.omega * self.omega + 0.5 * self.q * x[0] * x[0] + self.k * x[1];
            let across = self.lambda + 0.5 * self.c * x[1] * x[1];
            let mixed = self.k * x[0];
            Ok(vec![
                along * v[0] + mixed * v[1],
                mixed * v[0] + across * v[1],
            ])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    const PLANE: Plane = Plane {
        omega: 7e-3,
        q: 2e-6,
        lambda: 2e-6,
        c: 0.0,
        k: 0.0,
        gradients: 0,
    };

    fn modes(pes: &mut Plane) -> LooseModes {
        let system = ColdSystem {
            masses: &[1.0, 1.0],
            x_ts: &[0.0, 0.0],
            e_ts: 0.0,
            molecule: false,
            periodic: false,
        };
        let motion = ExternalMotion::None;
        let modes = saddle_modes(pes, system.x_ts, system.masses, motion).expect("modes");
        LooseModes::new(pes, &system, &modes).expect("derivatives")
    }

    /// `x / sinh x` of the mode at `ratio` times the crossover `β`.
    fn share(ratio: f64) -> f64 {
        let x = PI * ratio * PLANE.lambda.sqrt() / PLANE.omega;
        x / x.sinh()
    }

    #[test]
    fn a_harmonic_mode_adds_nothing() {
        let mut pes = PLANE;
        let own = modes(&mut pes);
        for ratio in [0.1, 0.9, 1.0, 1.3] {
            // The integral ends at `TOP` and has finite steps.
            assert!(own.size(ratio * own.beta_c).unwrap() < 2e-6);
        }
        assert_eq!(pes.gradients, 4);
        let mut stiff = Plane {
            lambda: 1e-4,
            c: 1e-6,
            ..PLANE
        };
        let own = modes(&mut stiff);
        assert_eq!(own.size(own.beta_c).unwrap(), 0.0);
        assert_eq!(stiff.gradients, 0);
    }

    #[test]
    fn a_quartic_mode_adds_its_integral() {
        let own = modes(&mut Plane { c: 3e-9, ..PLANE });
        for ratio in [0.3, 1.0, 1.2] {
            let beta = ratio * own.beta_c;
            let step = 1e-3 / (beta * PLANE.lambda).sqrt();
            let integral: f64 = (-9000..9000)
                .map(|i| {
                    let y = (f64::from(i) + 0.5) * step;
                    let energy = 0.5 * PLANE.lambda * y * y + 3e-9 * y.powi(4) / 24.0;
                    (-beta * energy).exp() * step
                })
                .sum();
            let expected = (integral / (2.0 * PI / (beta * PLANE.lambda)).sqrt()).ln();
            let found = own.size(beta).unwrap();
            assert!(
                (found + share(ratio) * expected).abs() < 1e-5,
                "{found} {expected}"
            );
            assert_eq!(own.at_saddle(beta).unwrap(), found);
        }
    }

    /// At the crossover `κ` is `√(πA)`, and `A` falls as the quartic part grows.
    #[test]
    fn a_mode_that_follows_the_path_adds_its_part_of_the_barrier() {
        let k = 9e-7;
        let own = modes(&mut Plane { k, ..PLANE });
        let barrier = PLANE.omega * PLANE.omega;
        let taken = k * k * (2.0 / PLANE.lambda + 1.0 / (PLANE.lambda + 4.0 * barrier));
        assert!((own.quartic - (PLANE.q - taken)).abs() < 1e-6 * PLANE.q);
        let expected = share(1.0) * 0.5 * (PLANE.q / (PLANE.q - taken)).ln();
        let found = own.size(own.beta_c).unwrap();
        assert!((found - expected).abs() < 1e-4, "{found} {expected}");
        let hot = own.size(0.3 * own.beta_c).unwrap();
        assert!(hot < 0.1 * found, "{hot}");
        let whole = modes(&mut Plane { k: 2e-6, ..PLANE });
        assert!(whole.size(whole.beta_c).is_err());
    }

    #[test]
    fn the_bend_of_a_linear_molecule_is_radial() {
        let mode = Mode {
            curvature: 2e-6,
            cubic: 0.0,
            quartic: 3e-9,
            taken: 0.0,
            radial: true,
            volume: Volume(Vec::new()),
        };
        let beta = 900.0;
        let g = beta * mode.quartic / (24.0 * (beta * mode.curvature).powi(2));
        let expected = 0.5 * (PI / (4.0 * g)).sqrt() * erfcx(0.25 / g.sqrt());
        assert!((mode.shift(beta) - expected.ln()).abs() < 1e-4);
        let own = LooseModes {
            beta_c: beta,
            omega: 2.0 * PI / beta,
            quartic: 1e-6,
            modes: vec![mode],
        };
        assert!(own.size(beta).unwrap() > 0.1);
    }

    #[test]
    fn a_potential_that_falls_ends_at_its_top() {
        let mode = Mode {
            curvature: 1e-6,
            cubic: 0.0,
            quartic: -4e-10,
            taken: 0.0,
            radial: false,
            volume: Volume(Vec::new()),
        };
        let shift = mode.shift(1000.0);
        assert!(shift.is_finite() && shift.abs() < 1.0, "{shift}");
    }

    /// The volume of the rotations is the root of the determinant of the inertia
    /// to first order.
    #[test]
    fn the_volume_follows_the_inertia() {
        let masses: Vec<f64> = [29000.0, 1837.0, 22000.0]
            .iter()
            .flat_map(|mass| [*mass; 3])
            .collect();
        let x = [-2.1, 0.6, 0.1, 0.0, -0.2, 0.0, 2.3, 0.5, -0.3];
        let motion = ExternalMotion::Molecule { linear: false };
        let (rigid, _, _) = projection_basis(&x, &masses, motion).unwrap();
        let k = rigid.len() / 9;
        let mut vector = vec![0.1, -0.4, 0.2, 0.7, 0.9, -0.3, 0.2, 0.1, 0.5];
        for c in 0..k {
            let part: f64 = (0..9).map(|i| rigid[i * k + c] * vector[i]).sum();
            for i in 0..9 {
                vector[i] -= part * rigid[i * k + c];
            }
        }
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let modes = SaddleModes {
            mode: vector.clone(),
            values: vec![1.0],
            vectors: vec![vector.clone()],
            products: 0,
            enclosure: None,
        };
        let volume = volumes(&system, motion, &modes).unwrap().remove(0);
        assert!((volume.at(0.0) - 1.0).abs() < 1e-14);
        let root = |q: f64| -> f64 {
            let moved: Vec<f64> = (0..9)
                .map(|i| x[i] + q * vector[i] / masses[i].sqrt())
                .collect();
            let inertia = principal_inertia(&moved, &masses).unwrap();
            inertia.moments.iter().product::<f64>().sqrt()
        };
        let step = 0.1;
        let expected = (root(step) - root(-step)) / (2.0 * step * root(0.0));
        let found = (volume.at(step) - volume.at(-step)) / (2.0 * step);
        assert!(
            (found - expected).abs() < 1e-3 * expected.abs(),
            "{found} {expected}"
        );
    }
}
