//! What the levels along single vibrations add to the first order.
//!
//! In a well with a flat part the energy bends away from its cubic and quartic terms, and the
//! first order can give half of what the vibration changes in `ln Z`. The energy along one
//! vibration costs few calls and has its levels exactly. This is
//!
//! ```text
//! ln Z(levels) - ln Z(harmonic) - first order of the same curve
//! ```
//!
//! for each vibration at a geometry. The other vibrations follow on the path of least energy to
//! second order, `y_j = -V_kkj t^2 / (2 (w_j^2 + w_k^2))`. In the crossing the molecule stays on
//! the crossing. What two vibrations do together beyond the first order is not in it.

use std::collections::BTreeMap;

use super::*;

/// Distance of two energies in standard deviations of the lowest level. A hot vibration takes two
/// or four steps at once.
const STEP: f64 = 0.75;
/// The walk ends after this many standard deviations at the temperature.
const FARTHEST: f64 = 9.0;
/// A softer vibration than this times `k_B T` is not followed.
const SOFTEST: f64 = 0.5;
/// First-order parts of a vibration below which its levels are not looked for.
const NOTICEABLE: f64 = 0.05;
/// Largest energy that a step to the crossing may leave out, in quanta of the vibration.
const OFF_THE_CROSSING: f64 = 0.003;
/// Steps to the crossing at one place.
const STEPS_TO_CROSSING: usize = 4;

/// Energy above that of the start, and its slope.
#[derive(Clone, Copy, Debug, Default)]
struct Place {
    energy: f64,
    slope: f64,
}

/// What one step along a vibration finds.
#[derive(Clone, Copy, Debug)]
enum Found {
    /// The coordinate across the crossing and its slope are zero without a crossing.
    Place { place: Place, across: [f64; 2] },
    /// The crossing turns back before this step and has no place here.
    NoCrossing,
    /// An engine has no energy.
    NoEnergy,
}

/// The direction across the crossing.
#[derive(Clone, Debug)]
struct Across {
    way: Vec<f64>,
    /// Curvatures of the mean and of the difference, this one over its slope.
    curvatures: [f64; 2],
}

/// The energy along one vibration.
pub(super) struct Curve {
    frequency: f64,
    way: Vec<f64>,
    /// The others follow by this times the square of the step.
    follow: Vec<f64>,
    across: Option<Across>,
    third: f64,
    fourth: f64,
    /// What was asked for, in steps of the lowest level.
    known: RefCell<BTreeMap<i32, Found>>,
}

/// The surfaces that the curves of one geometry lie on.
pub(super) struct Ground<'a> {
    pub engines: &'a [RefCell<EngineGate>],
    pub start: &'a [f64],
    pub masses: &'a [f64],
    /// Shares of the surfaces in their mean, and the energy of this at the start.
    pub shares: [f64; 2],
    pub rest: f64,
    /// Noise of an energy and of a component of a force on each surface.
    pub noise: [[f64; 2]; 2],
}

/// What the levels add, and the square of what noise does to it.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Added {
    pub log: f64,
    pub noise: f64,
}

impl Curve {
    /// The curves of all vibrations of an expansion. `normal` is the direction across the crossing.
    pub fn all(own: &Expansion, modes: &[(f64, Vec<f64>)], normal: Option<&[f64]>) -> Vec<Self> {
        let n = modes.len();
        let size = n + own.turns;
        let curve = |k: usize| {
            let frequency = modes[k].0;
            let third = |j: usize| own.third[0][(k * size + k) * size + j];
            let pull = |j: usize| {
                let bent = own.seam.as_ref().map_or(0.0, |seam| {
                    seam.slant[j] * seam.bend[k * size + k]
                        + 2.0 * seam.slant[k] * seam.bend[k * size + j]
                });
                third(j) + bent
            };
            let steps: Vec<f64> = (0..n)
                .map(|j| {
                    let stiffness = modes[j].0.powi(2) + frequency * frequency;
                    if j == k {
                        0.0
                    } else {
                        -0.5 * pull(j) / stiffness
                    }
                })
                .collect();
            let mut follow = vec![0.0; modes[k].1.len()];
            for (step, (_, mode)) in steps.iter().zip(modes) {
                (follow.iter_mut().zip(mode)).for_each(|(sum, part)| *sum += step * part);
            }
            let mut quartic = vec![own.fourth[0][k * size + k] / 24.0];
            for (j, step) in steps.iter().enumerate() {
                quartic.push(0.5 * step * (modes[j].0.powi(2) * step + third(j)));
            }
            let across = own.seam.as_ref().zip(normal).map(|(seam, normal)| {
                let steep = blue_norm2(normal);
                let along = |of: &[f64]| exact_dot_f64(&of[..n], &steps);
                let second = 0.5 * seam.bend[k * size + k];
                // The coordinate across it is `second t^2 + third t^3` next to the start.
                let third = along(&seam.bend[k * size..])
                    - seam.gap_slant[k] * second
                    - seam.gap_third[0][k * size + k] / 6.0;
                quartic.extend([
                    seam.slant[k] * third,
                    along(&seam.slant) * second,
                    0.5 * seam.across * second * second,
                    0.5 * seam.third_across[k * size + k] * second,
                ]);
                Across {
                    way: normal.iter().map(|part| part / steep).collect(),
                    curvatures: [seam.across, seam.gap_across],
                }
            });
            Self {
                frequency,
                way: modes[k].1.clone(),
                follow,
                across,
                third: pull(k),
                fourth: 24.0 * exact_sum_f64(&quartic),
                known: RefCell::default(),
            }
        };
        (0..n).map(curve).collect()
    }

    fn width(&self, beta: f64) -> f64 {
        0.5 / (self.frequency * (0.5 * beta * self.frequency).tanh())
    }

    /// The first order of the curve: the fourth derivative, and the square of the third.
    fn first_order(&self, beta: f64) -> Result<[f64; 2], SiError> {
        let (w, width) = (self.frequency, self.width(beta));
        let cubes = half_period(beta, w)?.into_iter().map(|[time, weight]| {
            let ends = (-w * time).exp() + (-w * (beta - time)).exp();
            weight * (ends / (2.0 * w * -(-beta * w).exp_m1())).powi(3)
        });
        let sunset = beta / 6.0 * cubes.sum::<f64>();
        let tadpole = 0.125 * beta * (width / w).powi(2);
        Ok([
            -0.125 * beta * self.fourth * width * width,
            self.third.powi(2) * (tadpole + sunset),
        ])
    }

    fn added(&self, beta: f64, ground: &Ground, cost: &mut Cost) -> Result<Added, SiError> {
        let [quartic, cubic] = self.first_order(beta)?;
        if beta * self.frequency < SOFTEST || quartic.abs() + cubic < NOTICEABLE {
            return Ok(Added::default());
        }
        let walk = self.walk(beta, ground, cost)?;
        let noise = ground.noise_along(&self.way);
        let levels = of_levels(&walk, self.frequency, beta, noise)?;
        Ok(Added {
            log: exact_sum_f64(&[levels.log, -quartic, -cubic]),
            ..levels
        })
    }

    /// The places from one end to the other, in order.
    fn walk(
        &self,
        beta: f64,
        ground: &Ground,
        cost: &mut Cost,
    ) -> Result<Vec<(f64, Place)>, SiError> {
        let lowest = STEP / (2.0 * self.frequency).sqrt();
        let width = self.width(beta).sqrt();
        let mut stride = 1_i32;
        while f64::from(2 * stride) * lowest <= STEP * width {
            stride *= 2;
        }
        let top = highest(self.frequency, beta);
        let mut walk = vec![(0.0, Place::default())];
        for side in [-1, 1] {
            let mut places: Vec<(f64, Place)> = Vec::new();
            let (mut last, mut peak) = (0.0, (0.0, 0));
            // The slope of the coordinate across the crossing here and one step before.
            let mut near = [[0.0; 2]; 2];
            while (places.len() as f64) * f64::from(stride) * lowest < FARTHEST * width {
                let steps = side * stride * (places.len() as i32 + 1);
                let step = f64::from(steps) * lowest;
                let known = self.known.borrow().get(&steps).copied();
                let found = known.unwrap_or_else(|| {
                    let ahead = 1.5 * near[0][1] - 0.5 * near[1][1];
                    let height = near[0][0] + f64::from(side * stride) * lowest * ahead;
                    let found = self.find(step, height, ground, cost);
                    self.known.borrow_mut().insert(steps, found);
                    found
                });
                let place = match found {
                    Found::Place { place, across } => {
                        near = [across, near[0]];
                        place
                    }
                    Found::NoCrossing => {
                        let energy = top / beta;
                        places.push((step, Place { energy, slope: 0.0 }));
                        break;
                    }
                    Found::NoEnergy if last < 0.5 * top => {
                        return Err(SiError::runtime(format!(
                            "an engine has no energy along the vibration of {:.0} cm^-1 beyond \
                             {last:.1} k_B T",
                            self.frequency / INVERSE_CM
                        )));
                    }
                    Found::NoEnergy => break,
                };
                last = beta * place.energy;
                places.push((step, place));
                if last > peak.0 {
                    peak = (last, places.len());
                }
                // Another place of about the same energy is a well of its own, which begins at the
                // top between the two.
                if last < -0.5 || last < 1.0 && peak.0 - last > 1.0 {
                    let end = if peak.1 > 0 { peak.1 } else { places.len() - 1 };
                    places.truncate(end);
                    break;
                }
                if last > top {
                    break;
                }
            }
            if side < 0 {
                places.reverse();
                walk.splice(0..0, places);
            } else {
                walk.extend(places);
            }
        }
        if walk.len() < 3 {
            return Err(SiError::runtime(format!(
                "the energy along the vibration of {:.0} cm^-1 has no well",
                self.frequency / INVERSE_CM
            )));
        }
        Ok(walk)
    }

    /// `height` is where to look for the crossing first.
    fn find(&self, step: f64, mut height: f64, ground: &Ground, cost: &mut Cost) -> Found {
        let parts = || self.way.iter().zip(&self.follow);
        let change: Vec<f64> = parts().map(|(w, f)| step * (w + step * f)).collect();
        let along: Vec<f64> = parts().map(|(w, f)| w + 2.0 * step * f).collect();
        let Some(across) = &self.across else {
            let Some(states) = ground.at(&change, cost) else {
                return Found::NoEnergy;
            };
            let (energy, slope) = ground.mean(&states);
            let slope = exact_dot_f64(&slope, &along);
            return Found::Place {
                place: Place { energy, slope },
                across: [0.0; 2],
            };
        };
        for _ in 0..STEPS_TO_CROSSING {
            let mut there = change.clone();
            (there.iter_mut().zip(&across.way)).for_each(|(sum, part)| *sum += height * part);
            let Some(states) = ground.at(&there, cost) else {
                return Found::NoEnergy;
            };
            let (energy, mean) = ground.mean(&states);
            let [(first, on_first), (second, on_second)] = states.as_slice() else {
                return Found::NoCrossing;
            };
            let gap: Vec<f64> = on_first.iter().zip(on_second).map(|(a, b)| a - b).collect();
            let [steep, slant] = [&gap, &mean].map(|of| exact_dot_f64(of, &across.way));
            let left = (second - first) / steep;
            let [of_mean, of_gap] = across.curvatures;
            let open = 0.5 * left * left * (of_mean.abs() + (slant * of_gap).abs());
            if !open.is_finite() {
                return Found::NoCrossing;
            }
            height += left;
            if open < OFF_THE_CROSSING * self.frequency {
                let energy = exact_sum_f64(&[energy, slant * left, 0.5 * of_mean * left * left]);
                let rise = -exact_dot_f64(&gap, &along) / steep;
                let slope = exact_dot_f64(&mean, &along) + rise * slant;
                return Found::Place {
                    place: Place { energy, slope },
                    across: [height, rise],
                };
            }
        }
        Found::NoCrossing
    }
}

/// Energy times `beta` above which no level counts.
fn highest(frequency: f64, beta: f64) -> f64 {
    12.0 + 6.0 * beta * frequency
}

impl Ground<'_> {
    /// The energies above the start and the slopes in the mass-weighted coordinates.
    fn at(&self, change: &[f64], cost: &mut Cost) -> Option<Vec<(f64, Vec<f64>)>> {
        let moved = self.start.iter().zip(change).zip(self.masses);
        let moved: Vec<f64> = moved.map(|((x, c), mass)| x + c / mass.sqrt()).collect();
        let states = self.engines.iter().map(|engine| {
            cost.gradients += 1;
            let (energy, gradient) = engine.borrow_mut().one(&moved).ok()?;
            let slope: Vec<f64> = (gradient.iter().zip(self.masses))
                .map(|(g, mass)| g / mass.sqrt())
                .collect();
            let is_finite = energy.is_finite() && slope.iter().all(|part| part.is_finite());
            is_finite.then_some((energy - self.rest, slope))
        });
        states.collect()
    }

    fn mean(&self, states: &[(f64, Vec<f64>)]) -> (f64, Vec<f64>) {
        let mut slope = vec![0.0; self.start.len()];
        let mut energy = 0.0;
        for ((own, along), share) in states.iter().zip(self.shares) {
            energy += share * own;
            (slope.iter_mut().zip(along)).for_each(|(sum, part)| *sum += share * part);
        }
        (energy, slope)
    }

    /// Squares of the noise of an energy and of a slope along a direction.
    fn noise_along(&self, way: &[f64]) -> [f64; 2] {
        let parts = way.iter().zip(self.masses).map(|(part, m)| part * part / m);
        let lever: f64 = parts.sum();
        let squares = |which: usize| -> f64 {
            let own = self.noise.iter().zip(self.shares);
            own.map(|(noise, share)| (share * noise[which]).powi(2))
                .sum()
        };
        [squares(0), lever * squares(1)]
    }
}

/// The sum for all vibrations of a geometry.
pub(super) fn added(
    curves: &[Curve],
    beta: f64,
    ground: &Ground,
    cost: &mut Cost,
) -> Result<Added, SiError> {
    let parts = (curves.iter())
        .map(|curve| curve.added(beta, ground, cost))
        .collect::<Result<Vec<_>, _>>()?;
    let sum = |of: &dyn Fn(&Added) -> f64| exact_sum_f64(&parts.iter().map(of).collect::<Vec<_>>());
    Ok(Added {
        log: sum(&|part| part.log),
        noise: sum(&|part| part.noise),
    })
}

/// `ln Z` of the levels between walls at both ends of `walk`, less that of the harmonic ones.
/// `noise` has the squares of that of an energy and of a slope.
fn of_levels(
    walk: &[(f64, Place)],
    frequency: f64,
    beta: f64,
    noise: [f64; 2],
) -> Result<Added, SiError> {
    let (start, end) = (walk[0].0, walk[walk.len() - 1].0);
    // Both the harmonic levels and the fastest thermal motion need several points in a wave.
    let finest = (0.35 / frequency.sqrt()).min(0.6 * (beta / 40.0).sqrt());
    let n = ((end - start) / finest).ceil().max(60.0) as usize + 1;
    let step = (end - start) / (n - 1) as f64;
    let top = 2.0 * highest(frequency, beta) / beta;
    // What each energy and each slope of the walk adds to the energy at a point.
    let parts: Vec<(usize, [f64; 4])> = (0..n)
        .map(|i| {
            let x = start + i as f64 * step;
            let at = walk[1..walk.len() - 1].partition_point(|(place, _)| *place <= x);
            let long = walk[at + 1].0 - walk[at].0;
            let s = ((x - walk[at].0) / long).clamp(0.0, 1.0);
            let r = 1.0 - s;
            let shape = [
                (1.0 + 2.0 * s) * r * r,
                s * s * (1.0 + 2.0 * r),
                long * s * r * r,
                -long * s * s * r,
            ];
            (at, shape)
        })
        .collect();
    let energy_of = |(at, shape): &(usize, [f64; 4])| {
        let [(left, a), (right, b)] = [walk[*at], walk[at + 1]];
        // A cubic between a low place and one far up a wall would go below both.
        let secant = (b.energy - a.energy) / (right - left);
        let kept = [a.slope, b.slope].map(|slope| {
            let is_wall = beta * a.energy.max(b.energy) >= highest(frequency, beta) * (1.0 - 1e-12);
            if is_wall && slope * secant > 0.0 {
                slope.signum() * slope.abs().min(3.0 * secant.abs())
            } else {
                slope
            }
        });
        exact_dot_f64(shape, &[a.energy, b.energy, kept[0], kept[1]]).min(top)
    };
    let mut matrix = vec![0.0; n * n];
    for (at, value) in matrix.iter_mut().enumerate() {
        let apart = (at / n).abs_diff(at % n);
        *value = if apart == 0 {
            PI * PI / (6.0 * step * step) + energy_of(&parts[at / n])
        } else {
            let sign = if apart % 2 == 0 { 1.0 } else { -1.0 };
            sign / (apart as f64 * step).powi(2)
        };
    }
    let (levels, states) = linalg::eigh(&matrix, n)?;
    let weights: Vec<f64> = (levels.iter())
        .map(|level| (-beta * (level - levels[0])).exp())
        .collect();
    let sum = exact_sum_f64(&weights);
    let mut effects = vec![[0.0; 2]; walk.len()];
    for (i, (at, shape)) in parts.iter().enumerate() {
        let row = states[i * n..(i + 1) * n].iter().zip(&weights);
        let share = -beta * row.map(|(part, w)| part * part * w).sum::<f64>() / sum;
        for side in [0, 1] {
            effects[at + side][0] += share * shape[side];
            effects[at + side][1] += share * shape[2 + side];
        }
    }
    let of_noise = effects.iter().flatten().zip(noise.iter().cycle());
    let quantum = beta * frequency;
    let harmonic = -0.5 * quantum - (-(-quantum).exp_m1()).ln();
    Ok(Added {
        log: exact_sum_f64(&[sum.ln(), -beta * levels[0], -harmonic]),
        noise: of_noise
            .map(|(effect, noise)| effect * effect * noise)
            .sum(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn along(energy: fn(f64) -> [f64; 2], step: f64, ends: [i32; 2]) -> Vec<(f64, Place)> {
        (ends[0]..=ends[1])
            .map(|k| {
                let x = f64::from(k) * step;
                let [energy, slope] = energy(x);
                (x, Place { energy, slope })
            })
            .collect()
    }

    /// `ln Z` of `x^2/2 + x^4` and of `x^2/2 - 0.35 x^3 + 0.0625 x^4`, whose slope is almost zero
    /// at 2.8, from the matrix in 200 states of the oscillator.
    #[test]
    fn curves_have_the_sum_over_their_levels() {
        let quartic: fn(f64) -> [f64; 2] = |x| [0.5 * x * x + x.powi(4), x + 4.0 * x.powi(3)];
        let flat: fn(f64) -> [f64; 2] = |x| {
            let energy = 0.5 * x * x - 0.35 * x.powi(3) + 0.0625 * x.powi(4);
            [energy, x - 1.05 * x * x + 0.25 * x.powi(3)]
        };
        for (energy, beta, exact) in [
            (quartic, 1.0, -0.657_104_884_9),
            (quartic, 3.0, -2.408_294_116_3),
            (flat, 1.0, 0.457_852_123_7),
            (flat, 3.0, -0.653_044_175_0),
        ] {
            let walk = along(energy, 0.25, [-20, 20]);
            let found = of_levels(&walk, 1.0, beta, [0.0; 2]).unwrap();
            let harmonic = -(2.0 * (0.5 * beta).sinh()).ln();
            assert!(
                (found.log + harmonic - exact).abs() < 2e-3,
                "{found:?} {exact}"
            );
            assert_eq!(found.noise, 0.0);
        }
    }

    #[test]
    fn the_noise_of_an_energy_moves_the_levels_by_its_weight() {
        let harmonic = |x: f64| [0.5 * x * x, x];
        let walk = along(harmonic, 0.75, [-14, 14]);
        for beta in [0.5, 3.0] {
            let calm = of_levels(&walk, 1.0, beta, [1.0, 0.0]).unwrap();
            assert!(calm.log.abs() < 2e-3, "{calm:?}");
            let mut squares = 0.0;
            for k in 0..walk.len() {
                let mut other = walk.clone();
                other[k].1.energy += 1e-5;
                let moved = of_levels(&other, 1.0, beta, [0.0; 2]).unwrap();
                squares += ((moved.log - calm.log) / 1e-5).powi(2);
            }
            assert!(
                (squares / calm.noise - 1.0).abs() < 1e-2,
                "{squares} {calm:?}"
            );
        }
    }
}
