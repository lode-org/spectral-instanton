//! The orbits just below the crossover, solved one from the other.
//!
//! The uniform rate ([`crate::CrossoverFamily`]) reads its two functions from a
//! few orbits between the crossover and twice its inverse temperature. The cold
//! solver marches from the saddle to each of them. Here every orbit starts from
//! the ones before it.
//!
//! With `δ = β/β_c - 1` the cosines of these orbits are `c_k = δ^(k/2) y_k(δ)`,
//! with `δ` for `k = 0`, where `y_k` is smooth through the crossover. In
//! `δ/(1 + δ)` it is close to a straight line. The orbits that are known, with
//! their derivatives, predict the next one. The first one has a given amplitude
//! along the unstable mode and an unknown temperature, because at a given
//! temperature the path at rest is a solution too.
//!
//! These orbits have few cosines, so Newton's method solves the dense linear
//! system. Its Hessians are a model ([`crate::carried`]). Every residual reads
//! the forces of the surface, at no more places on the path than its cosines
//! need.
//!
//! The Hessians of the surface are measured at a few points of the finished
//! path, nested like those of [`crate::cold_ln_kappa_interpolated`]. `V`, `∇V`
//! and these Hessians along the path make a [`Tube`], a surface that holds next
//! to the path. The cold solver takes the rate from it, with all its tests and
//! without a call of the surface. The points are doubled until the rate settles.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use rgsafemath_core::dot2;

use crate::carried::{invariant_columns, NodalCurvature, Provenance};
use crate::cbe::{saddle_modes, SaddleModes};
use crate::chirp::{cosine_coefficients, ChirpMap};
use crate::cold::{
    cold_ln_kappa_from_uniform, rigid_motions_of_orbit, system_motion, ColdCurvature,
    ColdDeterminant, ColdFluctuation, ColdMap, ColdOptions, ColdRate, ColdSystem,
};
use crate::dct::cc_synthesize;
use crate::error::SiError;
use crate::interpolated::{chebyshev_lobatto, lengths_along, HessianTable};
use crate::linalg;
use crate::node_hessians::{rigid_motions_are_free, NodeHessians};
use crate::orbit_hessians::follow_the_gradient;
use crate::pes::{Pes, PesDeriv, Phase};
use crate::uniform_rate::{OwnOrbit, SolvedOrbit};

/// Panels of the half period that a path may have. Its nodes are the ends of
/// them, and it has as many cosines.
const PANELS: [usize; 8] = [8, 12, 16, 24, 32, 48, 64, 96];

/// `c_k` is taken as this power of `√(δ/(1 + δ))` at most, times a smooth
/// function.
const HIGHEST_POWER: usize = 6;

/// Largest order of the dense linear system.
const ORDER: usize = 3000;

/// Distance of an orbit from its solution, as the square root of twice the
/// action (in `ħ`) that it would cost on the parabola of the barrier.
const ORBIT: f64 = 2e-5;

/// Share of that distance that the cosines left out may have in it.
const TAIL: f64 = 1e-4;

/// Newton steps for one orbit.
const STEPS: usize = 24;

/// A Newton step of at least this part of the one before does not converge.
const STALLED: f64 = 0.7;

/// A search that does not converge any more is good enough at this distance.
const NOISY: f64 = 1e-3;

/// Factor from the distance of an orbit to the error of its `ln κ`.
const ORBIT_FACTOR: f64 = 50.0;

/// Action gap over `δ²` that the first guess of the amplitude assumes.
const FIRST_OPENING: f64 = 8.0;

/// Cells between the points of the Hessians on the finest level. The points of
/// a coarser one are every other of these, and so on.
const FINEST: usize = 64;

/// Cells between the points on the coarsest level.
const COARSEST: usize = 8;

/// Largest change of `ln κ` from one level to the next that ends the doubling.
const SETTLED: f64 = 5e-3;

/// Multiple of that change that the bar carries. On surfaces with a sharp or a
/// rough top the error of the finer level was up to 0.9 of the change, and far
/// less on a smooth one. A few more points between those of one level say less:
/// they missed all of it on the surface of H + H2.
const UNSEEN: f64 = 2.0;

/// Samples and equal cells of the path that measure its length.
const SAMPLES: usize = 4000;
const CELLS: usize = 1000;

/// Farthest a geometry may be from the path, in lengths of the path.
const TUBE: f64 = 0.05;

/// Relative asymmetry of a Hessian that is rounding.
const ROUNDING: f64 = 1e-11;

/// Multiple of the change of `ln κ` with one draw of the noise in the Hessians.
const NOISE: f64 = 2.0;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Integral of `cos² kφ` over the half period, by its length.
fn norm(k: usize) -> f64 {
    if k == 0 {
        1.0
    } else {
        0.5
    }
}

/// Second variation of the action for the cosines from `k = 0` on, or for the
/// sines from `k = 1` on, with mass-weighted Hessians at the ends of the panels.
/// It is written to the first rows and columns of the `n × n` `matrix`. Each row
/// is scaled by the norm of its function, which makes it symmetric.
fn second_variation(
    matrix: &mut [f64],
    n: usize,
    hessians: &[Vec<f64>],
    stiffness: f64,
    first: usize,
) {
    let panels = hessians.len() - 1;
    let d = hessians[0].len().isqrt();
    let function = |k: usize, j: usize| {
        let angle = PI * ((k * j) % (2 * panels)) as f64 / panels as f64;
        if first == 0 {
            rgsafemath_core::cos_certified(angle)
        } else {
            rgsafemath_core::sin_certified(angle)
        }
    };
    for (j, hessian) in hessians.iter().enumerate() {
        let end = j == 0 || j == panels;
        let weight = if end { 0.5 } else { 1.0 } / panels as f64;
        for k in first..panels {
            for l in first..panels {
                let w = weight * function(k, j) * function(l, j);
                for a in 0..d {
                    let row = ((k - first) * d + a) * n + (l - first) * d;
                    for b in 0..d {
                        matrix[row + b] += w * hessian[a * d + b];
                    }
                }
            }
        }
    }
    for k in first..panels {
        for a in 0..d {
            let i = (k - first) * d + a;
            matrix[i * n + i] += norm(k) * (k * k) as f64 * stiffness;
        }
    }
}

/// One solved orbit, for the start of the next. Coordinates are mass weighted.
struct Rung {
    delta: f64,
    coeff: Vec<f64>,
    /// `d coeff / dδ`.
    slope: Vec<f64>,
}

/// A path with the forces of the surface on it.
struct Path {
    coeff: Vec<f64>,
    panels: usize,
    energy: Vec<f64>,
    force: Vec<f64>,
}

/// One Newton step at a path.
struct Newton {
    step: Vec<f64>,
    /// Change of `ω²` when the amplitude is held.
    stiffen: f64,
    slope: Vec<f64>,
}

/// Solves orbits in the order of falling temperature.
pub(crate) struct Ladder<'s> {
    system: &'s ColdSystem<'s>,
    root: Vec<f64>,
    beta_c: f64,
    saddle: SaddleModes,
    /// Whether the Hessian has the rigid motions of a free molecule. `None`
    /// until the surface was asked.
    free: Option<bool>,
    rungs: Vec<Rung>,
    /// Model Hessians along the latest path.
    model: NodalCurvature,
}

impl<'s> Ladder<'s> {
    /// Whether `options` ask for nothing that these orbits do not have.
    pub(crate) fn takes<P: Pes>(pes: &P, options: &ColdOptions<'_>) -> bool {
        options.curvature == ColdCurvature::Interpolated
            && options.determinant == ColdDeterminant::UniformStormer
            && options.fluctuation == ColdFluctuation::Shooting
            && !options.certify.strict
            && !options.certify.jacobi_flow
            && !options.principal_axes
            && options.map == ColdMap::Chirp
            && pes.spatial_dimension().is_none_or(|n| n == 3)
            && NodeHessians::pays(pes)
    }

    pub(crate) fn new<P: Pes>(
        pes: &mut P,
        system: &'s ColdSystem<'s>,
        beta_c: f64,
        saddle: Option<&SaddleModes>,
    ) -> Result<Self, SiError> {
        pes.set_phase(Phase::Saddle);
        let saddle = match saddle {
            Some(saddle) => saddle.clone(),
            None => saddle_modes(pes, system.x_ts, system.masses, system_motion(system)?)?,
        };
        let model = NodalCurvature::at_saddle(&saddle, system.x_ts, system.masses, true)
            .ok_or_else(|| SiError::runtime("the saddle has no Hessian to start from"))?;
        let turns = NodeHessians::turns_freely(pes, system.molecule);
        Ok(Self {
            system,
            root: system.masses.iter().map(|m| m.sqrt()).collect(),
            beta_c,
            saddle,
            free: (!turns).then_some(false),
            rungs: Vec::new(),
            model,
        })
    }

    fn d(&self) -> usize {
        self.root.len()
    }

    fn cartesian(&self, path: &Path) -> Vec<f64> {
        (path.coeff.iter().zip(self.root.iter().cycle()))
            .map(|(c, root)| c / root)
            .collect()
    }

    /// `ω²` of the first cosine at `ratio` times the crossover `β`.
    fn stiffness(&self, ratio: f64) -> f64 {
        (2.0 * PI / (ratio * self.beta_c)).powi(2)
    }

    /// The orbit at `1 + delta`, which is farther from the crossover than the
    /// ones before: what the uniform rate reads from it, and its path.
    pub(crate) fn climb<P: Pes>(
        &mut self,
        pes: &mut P,
        delta: f64,
        options: ColdOptions<'_>,
    ) -> Result<(OwnOrbit, SolvedOrbit), SiError> {
        pes.set_phase(Phase::Orbit);
        let start = match self.predict(delta) {
            Some(start) => start,
            None => self.leave_the_saddle(pes, delta)?,
        };
        let (path, left) = self.settle(pes, delta, start)?;
        let found = self.rate(pes, delta, &path, left, options)?;
        // With the Hessians of the surface in place of the model.
        let slope = self
            .newton(&path, &self.model, self.stiffness(1.0 + delta), None)?
            .slope;
        self.rungs.push(Rung {
            delta,
            coeff: path.coeff,
            slope,
        });
        Ok(found)
    }

    /// Hermite extrapolation in `v = δ/(1 + δ)` through the last two orbits.
    fn predict(&self, delta: f64) -> Option<Vec<f64>> {
        let d = self.d();
        let known = &self.rungs[self.rungs.len().saturating_sub(2)..];
        let size = known.iter().map(|rung| rung.coeff.len()).max()?;
        let share = |delta: f64| delta / (1.0 + delta);
        let goal = share(delta);
        let mut out = vec![0.0; size];
        for (at, out) in out.iter_mut().enumerate() {
            let (k, a) = (at / d, at % d);
            let rest = if k == 0 {
                self.system.x_ts[a] * self.root[a]
            } else {
                0.0
            };
            let power = 0.5 * if k == 0 { 2 } else { k.min(HIGHEST_POWER) } as f64;
            let y: Vec<[f64; 3]> = known
                .iter()
                .map(|rung| {
                    let read = |values: &[f64]| values.get(at).copied().unwrap_or(0.0);
                    // `dv/dδ = (1 - v)²`.
                    let v = share(rung.delta);
                    let scale = rgsafemath_core::pow_certified(v, -power);
                    let value = scale
                        * (read(&rung.coeff) - if rung.coeff.len() > at { rest } else { 0.0 });
                    let slope = scale * read(&rung.slope) / ((1.0 - v) * (1.0 - v));
                    [v, value, slope - power * value / v]
                })
                .collect();
            let ahead = match y[..] {
                [[x, value, slope]] => value + slope * (goal - x),
                [[x0, y0, s0], [x1, y1, s1]] => {
                    let h = x1 - x0;
                    let t = (goal - x0) / h;
                    let (c2, c3) = (
                        3.0 * (y1 - y0) - h * (2.0 * s0 + s1),
                        2.0 * (y0 - y1) + h * (s0 + s1),
                    );
                    y0 + t * (h * s0 + t * (c2 + t * c3))
                }
                _ => return None,
            };
            *out = rest + rgsafemath_core::pow_certified(goal, power) * ahead;
        }
        Some(out)
    }

    /// A path of about the right amplitude for `delta`, from the saddle along
    /// its unstable mode.
    fn leave_the_saddle<P: Pes>(&mut self, pes: &mut P, delta: f64) -> Result<Vec<f64>, SiError> {
        let d = self.d();
        let lowest = (0..self.saddle.values.len())
            .min_by(|&a, &b| self.saddle.values[a].total_cmp(&self.saddle.values[b]))
            .ok_or_else(|| SiError::runtime("the saddle has no unstable mode"))?;
        let mode = self.saddle.vectors[lowest].clone();
        let top = self.stiffness(1.0);
        let mut amplitude = (4.0 * FIRST_OPENING * delta * self.beta_c).sqrt() / (2.0 * PI);
        let panels = PANELS[0];
        let mut coeff = vec![0.0; panels * d];
        for a in 0..d {
            coeff[a] = self.system.x_ts[a] * self.root[a];
            coeff[d + a] = amplitude * mode[a];
        }
        let mut stiffness = self.stiffness(1.0 + delta);
        for _ in 0..STEPS {
            let (path, model) = self.look(pes, &coeff, panels)?;
            let newton = self.newton(&path, &model, stiffness, Some((&mode, amplitude)))?;
            for (c, s) in coeff.iter_mut().zip(&newton.step) {
                *c += s;
            }
            stiffness += newton.stiffen;
            // `β` of this amplitude. It falls short of `β_c` where the barrier
            // is wider at the top than its parabola.
            let here = (top / stiffness).sqrt() - 1.0;
            let size = self.size(&newton.step, top, 1.0 + delta);
            if !(size < 0.5) && size.is_finite() {
                stiffness = stiffness.clamp(self.stiffness(1.0 + 2.0 * delta), top);
                continue;
            }
            if !(here > 0.0 && here.is_finite()) {
                return Err(SiError::runtime(
                    "the orbits do not leave the saddle towards lower temperature",
                ));
            }
            let factor = (delta / here).sqrt().clamp(1.0 / 3.0, 3.0);
            let near = (factor - 1.0).abs() < 0.1;
            amplitude *= factor;
            for (k, row) in coeff.chunks_exact_mut(d).enumerate() {
                for (a, c) in row.iter_mut().enumerate() {
                    let rest = if k == 0 {
                        self.system.x_ts[a] * self.root[a]
                    } else {
                        0.0
                    };
                    *c = rest + (*c - rest) * factor.powi(if k % 2 == 1 { 1 } else { 2 });
                }
            }
            if near && size < 0.3 {
                return Ok(coeff);
            }
            stiffness = self.stiffness(1.0 + delta);
        }
        Err(SiError::runtime(
            "no amplitude at the saddle gives the temperature of the first orbit",
        ))
    }

    /// Newton's method at a given temperature. Returns the path with its forces and
    /// the distance that is left.
    fn settle<P: Pes>(
        &mut self,
        pes: &mut P,
        delta: f64,
        mut coeff: Vec<f64>,
    ) -> Result<(Path, f64), SiError> {
        let ratio = 1.0 + delta;
        let stiffness = self.stiffness(ratio);
        let d = self.d();
        let mut before = f64::INFINITY;
        let mut goal = 0.02;
        let mut stalled = 0;
        let mut fewest = self
            .rungs
            .last()
            .map_or(PANELS[0], |rung| rung.coeff.len() / d);
        for _ in 0..STEPS {
            // Fewer panels again would move the orbit back, and forces between
            // too few of them mislead the model.
            let panels = self.panels(&coeff, stiffness, ratio, goal)?;
            // The tail of a path that is still far off says little.
            let most = PANELS
                .into_iter()
                .find(|&more| more > fewest)
                .unwrap_or(fewest);
            let panels = panels.clamp(fewest, most);
            let grew = panels > fewest;
            fewest = panels;
            coeff.resize(panels * d, 0.0);
            let (mut path, model) = self.look(pes, &coeff, panels)?;
            let newton = self.newton(&path, &model, stiffness, None)?;
            let size = self.size(&newton.step, stiffness, ratio);
            let shrinks = size / before;
            // Noise of the forces ends the search early.
            let noisy = shrinks > STALLED && !grew && size < NOISY;
            // More panels change what a step is measured on.
            if shrinks <= STALLED || grew {
                stalled = 0;
            } else if size > NOISY {
                stalled += 1;
                if stalled > 2 {
                    return Err(SiError::runtime(
                        "an orbit near the crossover does not converge from its neighbour",
                    ));
                }
            }
            for (c, s) in coeff.iter_mut().zip(&newton.step) {
                *c += s;
            }
            let left = if before.is_finite() {
                size * shrinks.clamp(0.02, 1.0)
            } else {
                size
            };
            let tail = self.tail(&coeff, stiffness, ratio, panels);
            if (noisy || left <= ORBIT) && tail <= TAIL {
                path.follow(&coeff, &newton.step, &model)?;
                return Ok((path, left + tail * ORBIT / TAIL));
            }
            goal = (0.1 * left).clamp(TAIL, 0.02);
            before = size;
        }
        Err(SiError::runtime(
            "an orbit near the crossover takes too many steps",
        ))
    }

    /// The forces along the path of `coeff`, and the model Hessians there.
    fn look<P: Pes>(
        &mut self,
        pes: &mut P,
        coeff: &[f64],
        panels: usize,
    ) -> Result<(Path, NodalCurvature), SiError> {
        let (d, nodes) = (self.d(), panels + 1);
        let mut x = cc_synthesize(coeff, panels, d, panels)?;
        for (value, root) in x.iter_mut().zip(self.root.iter().cycle()) {
            *value /= root;
        }
        let out = pes.try_evaluate(&x, nodes, d, 1)?;
        let gradient = out
            .gradient
            .ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
        if out.energy.len() != nodes || gradient.len() != nodes * d {
            return Err(SiError::value("the surface answers do not match the path"));
        }
        if gradient.iter().chain(&out.energy).any(|v| !v.is_finite()) {
            return Err(SiError::runtime("a force on the path is not finite"));
        }
        if self.free.is_none() {
            let stiffest = (self.saddle.values.iter()).fold(0.0_f64, |most, v| most.max(v.abs()));
            let masses = self.system.masses;
            self.free = Some(rigid_motions_are_free(
                pes,
                masses,
                &x[..d],
                &gradient[..d],
                stiffest,
            )?);
        }
        self.model = NodalCurvature::carried(&self.model, &x, &gradient, self.system.masses)?
            .ok_or_else(|| SiError::runtime("the model Hessians of an orbit are not finite"))?;
        let mut model = self.model.clone();
        follow_the_gradient(&mut model)?;
        let force = (gradient.iter().zip(self.root.iter().cycle()))
            .map(|(g, root)| g / root)
            .collect();
        let path = Path {
            coeff: coeff.to_vec(),
            panels,
            energy: out.energy.iter().map(|e| e - self.system.e_ts).collect(),
            force,
        };
        Ok((path, model))
    }

    /// The step to the solution, and the derivative of the solution by `δ`.
    /// `held` is a unit vector and the size that the first cosine keeps along
    /// it, with `ω²` unknown.
    fn newton(
        &self,
        path: &Path,
        model: &NodalCurvature,
        stiffness: f64,
        held: Option<(&[f64], f64)>,
    ) -> Result<Newton, SiError> {
        let (d, panels) = (self.d(), path.panels);
        let free = panels * d;
        let rigid = rigid_motions_of_orbit(self.system, &self.cartesian(path), panels)?;
        let n = free + rigid.len() + usize::from(held.is_some());
        if n > ORDER {
            return Err(SiError::runtime(
                "the system has too many coordinates for a dense orbit solve",
            ));
        }
        let force = cosine_coefficients(&path.force, panels, d, panels)?;
        let mut matrix = vec![0.0; n * n];
        let mut right = vec![0.0; 2 * n];
        second_variation(&mut matrix, n, &model.hessians, stiffness, 0);
        for k in 0..panels {
            let order = (k * k) as f64;
            for a in 0..d {
                let i = k * d + a;
                right[2 * i] = -norm(k) * (order * stiffness * path.coeff[i] + force[i]);
                right[2 * i + 1] = -norm(k) * order * path.coeff[i];
                if held.is_some() {
                    matrix[i * n + n - 1] = norm(k) * order * path.coeff[i];
                }
            }
        }
        for (column, motion) in rigid.iter().enumerate() {
            for (i, value) in motion.iter().enumerate() {
                matrix[i * n + free + column] = *value * stiffness;
                matrix[(free + column) * n + i] = *value * stiffness;
            }
        }
        if let Some((mode, amplitude)) = held {
            for (a, value) in mode.iter().enumerate() {
                matrix[(n - 1) * n + d + a] = *value;
            }
            right[2 * (n - 1)] = amplitude - dot(mode, &path.coeff[d..2 * d]);
        }
        let solved = linalg::solve_columns(&matrix, n, &right, 2)?;
        // `dω²/dδ` at `ω² = ω_c²/(1 + δ)²`.
        let turn = -2.0 * rgsafemath_core::pow_certified(stiffness, 1.5) * self.beta_c / (2.0 * PI);
        Ok(Newton {
            step: (0..free).map(|i| solved[2 * i]).collect(),
            stiffen: if held.is_some() {
                solved[2 * (n - 1)]
            } else {
                0.0
            },
            slope: (0..free).map(|i| turn * solved[2 * i + 1]).collect(),
        })
    }

    /// Size of cosine `k` with the squared length `square`.
    fn weigh(&self, k: usize, square: f64, stiffness: f64, ratio: f64) -> f64 {
        let bend = (k * k) as f64 * stiffness + self.stiffness(1.0);
        ratio * self.beta_c * norm(k) * bend * square
    }

    fn size(&self, step: &[f64], stiffness: f64, ratio: f64) -> f64 {
        step.chunks_exact(self.d())
            .enumerate()
            .map(|(k, row)| self.weigh(k, dot(row, row), stiffness, ratio))
            .sum::<f64>()
            .sqrt()
    }

    /// Size of the cosines from `panels` on, from the fall of those before.
    fn tail(&self, coeff: &[f64], stiffness: f64, ratio: f64, panels: usize) -> f64 {
        // Orbits of a symmetric barrier have only odd cosines along it, so two
        // of them are read together.
        let pairs: Vec<f64> = coeff[self.d()..]
            .chunks(2 * self.d())
            .enumerate()
            .map(|(pair, rows)| {
                rows.chunks_exact(self.d())
                    .enumerate()
                    .map(|(second, row)| {
                        self.weigh(2 * pair + 1 + second, dot(row, row), stiffness, ratio)
                    })
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let resolved = (pairs.iter())
            .rposition(|size| *size > 1e-3 * ORBIT)
            .unwrap_or(0);
        if resolved == 0 {
            return 0.0;
        }
        let whole =
            rgsafemath_core::pow_certified(pairs[resolved] / pairs[0], 1.0 / resolved as f64);
        let last = pairs[resolved] / pairs[resolved - 1];
        let falls = whole.max(last.min(0.9)).clamp(1e-3, 0.95);
        let beyond = 0.5 * (panels as f64 - 1.0) - resolved as f64;
        pairs[resolved] * rgsafemath_core::pow_certified(falls, beyond.max(0.0)) / (1.0 - falls)
    }

    /// The fewest panels whose cosines leave out no more than `goal`.
    fn panels(
        &self,
        coeff: &[f64],
        stiffness: f64,
        ratio: f64,
        goal: f64,
    ) -> Result<usize, SiError> {
        PANELS
            .into_iter()
            .find(|&panels| self.tail(coeff, stiffness, ratio, panels) <= goal)
            .ok_or_else(|| SiError::runtime("an orbit near the crossover needs too many cosines"))
    }

    /// The rate of the orbit `path` with Hessians at enough points of it.
    fn rate<P: Pes>(
        &mut self,
        pes: &mut P,
        delta: f64,
        path: &Path,
        left: f64,
        options: ColdOptions<'_>,
    ) -> Result<(OwnOrbit, SolvedOrbit), SiError> {
        let beta = (1.0 + delta) * self.beta_c;
        let centre = Centre::new(self, path)?;
        let mut measured = Measured::default();
        let mut options = options;
        let asked = options.ln_kappa_target;
        options.ln_kappa_target = crate::hill::LN_KAPPA_CERTIFICATION_BAR;
        options.curvature = ColdCurvature::Surface;
        let mut refusal = None;
        let sectors = Sectors::new(self, path, &centre, self.stiffness(1.0 + delta))?;
        let mut coarser = None;
        let mut cells = COARSEST;
        while cells <= FINEST {
            let points: Vec<usize> = (0..=FINEST).step_by(FINEST / cells).collect();
            cells *= 2;
            pes.set_phase(Phase::Hill);
            measured.refine(pes, &centre, &points, self.free == Some(true))?;
            let value = sectors.ln_fluctuation(&measured.table(&points, None)?)?;
            let change = coarser.map_or(f64::INFINITY, |before: f64| (value - before).abs());
            coarser = Some(value);
            if !(change <= SETTLED) {
                continue;
            }
            let mut noise = 0.0;
            if measured.is_noisy() {
                for &point in &points {
                    let drawn = measured.table(&points, Some(point))?;
                    noise += (sectors.ln_fluctuation(&drawn)? - value).powi(2);
                }
            }
            let tube = Tube::new(&mut *pes, &centre, measured.table(&points, None)?);
            let (mut own, rate) =
                match tube.own_orbit(self.system, beta, self.beta_c, options.reborrow(true)) {
                    Ok(found) => found,
                    Err(error) => {
                        refusal = Some(error);
                        continue;
                    }
                };
            own.bar += UNSEEN * change + NOISE * noise.sqrt() + ORBIT_FACTOR * left;
            own.force_noise = own.force_noise.map(|noise| noise.beside(asked));
            self.model = measured.along(&centre, path, &points)?;
            // The rate itself asks the tube and not the surface.
            let products = (points.len() * self.d()) as u64;
            let solved = SolvedOrbit::new(own.ratio, &rate, products)?;
            return Ok((own, solved));
        }
        Err(refusal.unwrap_or_else(|| {
            SiError::runtime(
                "the Hessians along an orbit near the crossover do not settle its rate",
            )
        }))
    }
}

impl Path {
    /// Moves the path by `step` to `coeff`, and its forces with the model.
    fn follow(
        &mut self,
        coeff: &[f64],
        step: &[f64],
        model: &NodalCurvature,
    ) -> Result<(), SiError> {
        let d = model.d;
        let moved = cc_synthesize(step, self.panels, d, self.panels)?;
        for (j, by) in moved.chunks_exact(d).enumerate() {
            let hessian = &model.hessians[j];
            let force = &mut self.force[j * d..(j + 1) * d];
            for a in 0..d {
                let change = dot(&hessian[a * d..(a + 1) * d], by);
                self.energy[j] += by[a] * (force[a] + 0.5 * change);
                force[a] += change;
            }
        }
        self.coeff = coeff.to_vec();
        Ok(())
    }
}

/// The path with cosines of its energy and forces, and its cells of equal
/// length.
struct Centre {
    root: Vec<f64>,
    e_ts: f64,
    x_ts: Vec<f64>,
    /// Mass-weighted Hessian of the saddle.
    top: Vec<f64>,
    panels: usize,
    coeff: Vec<f64>,
    energy: Vec<f64>,
    force: Vec<f64>,
    /// Mass-weighted positions of the cell ends, and the cosine of their angle.
    ends: Vec<f64>,
    turn: Vec<f64>,
    cell: f64,
}

/// `Σ c_k cos kφ` for each column of `coeff`.
fn series(coeff: &[f64], width: usize, phi: f64) -> Vec<f64> {
    let mut out = vec![0.0; width];
    for (k, row) in coeff.chunks_exact(width).enumerate() {
        let cosine = rgsafemath_core::cos_certified(k as f64 * phi);
        for (out, c) in out.iter_mut().zip(row) {
            *out += c * cosine;
        }
    }
    out
}

impl Centre {
    fn new(ladder: &Ladder<'_>, path: &Path) -> Result<Self, SiError> {
        let d = ladder.d();
        let panels = path.panels;
        let angle = |sample: f64| PI * sample / SAMPLES as f64;
        let lengths = lengths_along((0..=SAMPLES).map(|i| series(&path.coeff, d, angle(i as f64))));
        let total = lengths[SAMPLES];
        if !(total.is_finite() && total > 0.0) {
            return Err(SiError::runtime("the orbit has no finite positive length"));
        }
        let mut ends = Vec::with_capacity((CELLS + 1) * d);
        let mut turn = Vec::with_capacity(CELLS + 1);
        let mut below = 0;
        for end in 0..=CELLS {
            let target = total * end as f64 / CELLS as f64;
            while below + 2 < lengths.len() && lengths[below + 1] < target {
                below += 1;
            }
            let step = lengths[below + 1] - lengths[below];
            let part = if step > 0.0 {
                ((target - lengths[below]) / step).clamp(0.0, 1.0)
            } else {
                0.0
            };
            // The length goes as the cosine of the angle at both ends.
            let (a, b) = (
                rgsafemath_core::cos_certified(angle(below as f64)),
                rgsafemath_core::cos_certified(angle(below as f64 + 1.0)),
            );
            let cosine = (a + part * (b - a)).clamp(-1.0, 1.0);
            ends.extend(series(
                &path.coeff,
                d,
                rgsafemath_core::acos_certified(cosine),
            ));
            turn.push(cosine);
        }
        Ok(Self {
            root: ladder.root.clone(),
            e_ts: ladder.system.e_ts,
            x_ts: ladder.system.x_ts.to_vec(),
            top: NodalCurvature::at_saddle(
                &ladder.saddle,
                ladder.system.x_ts,
                ladder.system.masses,
                true,
            )
            .map(|mut model| model.hessians.remove(0))
            .ok_or_else(|| SiError::runtime("the saddle has no Hessian"))?,
            panels,
            coeff: path.coeff.clone(),
            energy: cosine_coefficients(&path.energy, panels + 1, 1, panels)?,
            force: {
                // The last cosine of the nodes has half the weight.
                cosine_coefficients(&path.force, panels + 1, d, panels)?
            },
            ends,
            turn,
            cell: total / CELLS as f64,
        }
        .halve_the_last())
    }

    /// The cosine that alternates between the nodes is counted twice by the
    /// projection.
    fn halve_the_last(mut self) -> Self {
        let d = self.root.len();
        let last = self.panels;
        self.energy[last] *= 0.5;
        self.force[last * d..].iter_mut().for_each(|c| *c *= 0.5);
        self
    }

    /// Angle at the place `u` of `[-1, 1]` along the length of the path.
    fn angle(&self, u: f64) -> f64 {
        let along = (0.5 * (u + 1.0) * CELLS as f64).clamp(0.0, CELLS as f64);
        let cell = (along as usize).min(CELLS - 1);
        let part = along - cell as f64;
        rgsafemath_core::acos_certified(
            (self.turn[cell] + part * (self.turn[cell + 1] - self.turn[cell])).clamp(-1.0, 1.0),
        )
    }

    fn end(&self, index: usize) -> &[f64] {
        let d = self.root.len();
        &self.ends[index * d..(index + 1) * d]
    }

    fn place_of_node(&self, q: &[f64]) -> Result<f64, SiError> {
        self.locate(q)
            .ok_or_else(|| SiError::runtime("a node of the path is not on it"))
    }

    /// Place along the path next to the mass-weighted `q`, or `None` when it is
    /// too far away.
    fn locate(&self, q: &[f64]) -> Option<f64> {
        let gap = |index: usize| -> f64 {
            (self.end(index).iter().zip(q))
                .map(|(end, at)| (at - end) * (at - end))
                .sum()
        };
        let (nearest, squared) = (0..=CELLS)
            .map(|index| (index, gap(index)))
            .min_by(|a, b| a.1.total_cmp(&b.1))?;
        if !(squared.sqrt() <= TUBE * self.cell * CELLS as f64) {
            return None;
        }
        let (low, high) = (nearest.saturating_sub(1), (nearest + 1).min(CELLS));
        let (mut along, mut chord) = (0.0, 0.0);
        for ((at, end), (a, b)) in
            (q.iter().zip(self.end(nearest))).zip(self.end(low).iter().zip(self.end(high)))
        {
            along += (at - end) * (b - a);
            chord += (b - a) * (b - a);
        }
        let place = nearest as f64 + (high - low) as f64 * along / chord;
        Some((2.0 * place / CELLS as f64 - 1.0).clamp(-1.0, 1.0))
    }
}

/// A Hessian of the surface and its antisymmetric part, which is the error of
/// the products. Mass weighted.
struct Sample {
    hessian: Vec<f64>,
    error: Vec<f64>,
}

/// The even and the odd sector of the fluctuations in the cosines and sines of a
/// path. They converge slowly with their number, and a change of the Hessians
/// between the measured points moves them like the determinant itself.
struct Sectors {
    stiffness: f64,
    /// Places of the ends of the panels.
    places: Vec<f64>,
    /// Rigid motions among the cosines and the shift in time among the sines,
    /// scaled to the size of the matrices.
    borders: [Vec<Vec<f64>>; 2],
}

impl Sectors {
    fn new(
        ladder: &Ladder<'_>,
        path: &Path,
        centre: &Centre,
        stiffness: f64,
    ) -> Result<Self, SiError> {
        let d = ladder.d();
        let rigid = rigid_motions_of_orbit(ladder.system, &ladder.cartesian(path), path.panels)?;
        let shift: Vec<f64> = (path.coeff.chunks_exact(d).enumerate().skip(1))
            .flat_map(|(k, row)| row.iter().map(move |c| k as f64 * c))
            .collect();
        let length = dot(&shift, &shift).sqrt();
        let scaled = |columns: Vec<Vec<f64>>, by: f64| -> Vec<Vec<f64>> {
            (columns.into_iter())
                .map(|column| column.iter().map(|value| value * by).collect())
                .collect()
        };
        let places = cc_synthesize(&path.coeff, path.panels, d, path.panels)?
            .chunks_exact(d)
            .map(|q| centre.place_of_node(q))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            stiffness,
            places,
            borders: [
                scaled(rigid, stiffness),
                scaled(vec![shift], stiffness / length),
            ],
        })
    }

    /// `-½ ln` of the determinants of both sectors with these Hessians.
    fn ln_fluctuation(&self, table: &HessianTable) -> Result<f64, SiError> {
        let hessians: Vec<Vec<f64>> = (self.places.iter())
            .map(|&place| table.at(place))
            .collect::<Result<_, _>>()?;
        let (panels, d) = (hessians.len() - 1, hessians[0].len().isqrt());
        let mut sum = 0.0;
        for (first, border) in self.borders.iter().enumerate() {
            let free = (panels - first) * d;
            let n = free + border.len();
            let mut matrix = vec![0.0; n * n];
            second_variation(&mut matrix, n, &hessians, self.stiffness, first);
            for (column, motion) in border.iter().enumerate() {
                for (i, value) in motion.iter().enumerate() {
                    matrix[i * n + free + column] = *value;
                    matrix[(free + column) * n + i] = *value;
                }
            }
            sum += linalg::lu_logabs(&matrix, n)?;
        }
        Ok(-0.5 * sum)
    }
}

/// The Hessians of the surface by their place `j` on the path, which is
/// `cos(πj/FINEST)` of its length.
#[derive(Default)]
struct Measured(BTreeMap<usize, Sample>);

impl Measured {
    fn refine<P: Pes>(
        &mut self,
        pes: &mut P,
        centre: &Centre,
        points: &[usize],
        free: bool,
    ) -> Result<(), SiError> {
        let d = centre.root.len();
        let nodes = chebyshev_lobatto(FINEST + 1);
        for &point in points {
            if self.0.contains_key(&point) {
                continue;
            }
            let phi = centre.angle(nodes[point]);
            let mut x = series(&centre.coeff, d, phi);
            let mut g = series(&centre.force, d, phi);
            for a in 0..d {
                x[a] /= centre.root[a];
                g[a] *= centre.root[a];
            }
            let raw = match pes.whole_hessian(&x)? {
                Some(hessian) => hessian,
                None if free => {
                    let mut products = 0;
                    invariant_columns(pes, &x, &g, &mut products)?
                }
                None => {
                    let axes = |b: usize| {
                        let mut axis = vec![0.0; d];
                        axis[b] = 1.0;
                        axis
                    };
                    pes.expect_products(&mut (0..d).map(|b| (x.clone(), axes(b))));
                    let mut raw = vec![0.0; d * d];
                    for b in 0..d {
                        let column = pes.product(&x, &axes(b))?;
                        if column.len() != d {
                            return Err(SiError::value("directional product length"));
                        }
                        for a in 0..d {
                            raw[a * d + b] = column[a];
                        }
                    }
                    raw
                }
            };
            if raw.len() != d * d || raw.iter().any(|value| !value.is_finite()) {
                return Err(SiError::runtime("a Hessian on the path is not finite"));
            }
            let part = |sign: f64| -> Vec<f64> {
                (0..d * d)
                    .map(|ab| {
                        let (a, b) = (ab / d, ab % d);
                        0.5 * (raw[a * d + b] + sign * raw[b * d + a])
                            / (centre.root[a] * centre.root[b])
                    })
                    .collect()
            };
            self.0.insert(
                point,
                Sample {
                    hessian: part(1.0),
                    error: part(-1.0),
                },
            );
        }
        Ok(())
    }

    fn is_noisy(&self) -> bool {
        let largest = |of: fn(&Sample) -> &Vec<f64>| {
            (self.0.values().flat_map(of)).fold(0.0_f64, |most, value| most.max(value.abs()))
        };
        largest(|sample| &sample.error) > ROUNDING * largest(|sample| &sample.hessian)
    }

    /// The Hessians between `points`. `noisy` is moved by one draw of its error:
    /// the error of an entry above the diagonal is as large as its antisymmetric
    /// part and has nothing to do with its sign.
    fn table(&self, points: &[usize], noisy: Option<usize>) -> Result<HessianTable, SiError> {
        let nodes = chebyshev_lobatto(FINEST + 1);
        let drawn: Vec<Vec<f64>> = points
            .iter()
            .map(|point| {
                let sample = self
                    .0
                    .get(point)
                    .ok_or_else(|| SiError::runtime("a Hessian on the path is missing"))?;
                let mut hessian = sample.hessian.clone();
                if noisy == Some(*point) {
                    let d = hessian.len().isqrt();
                    for (ab, value) in hessian.iter_mut().enumerate() {
                        let (a, b) = (ab / d, ab % d);
                        *value += sample.error[a.min(b) * d + a.max(b)];
                    }
                }
                Ok(hessian)
            })
            .collect::<Result<_, SiError>>()?;
        let measured: Vec<&[f64]> = drawn.iter().map(Vec::as_slice).collect();
        HessianTable::new(
            points.iter().map(|&point| nodes[point]).collect(),
            &measured,
        )
    }

    /// The Hessians at the nodes of `path`, for the search of the next orbit.
    fn along(
        &self,
        centre: &Centre,
        path: &Path,
        points: &[usize],
    ) -> Result<NodalCurvature, SiError> {
        let d = centre.root.len();
        let table = self.table(points, None)?;
        let q = cc_synthesize(&path.coeff, path.panels, d, path.panels)?;
        let hessians = q
            .chunks_exact(d)
            .map(|q| table.at(centre.place_of_node(q)?))
            .collect::<Result<_, _>>()?;
        Ok(NodalCurvature {
            d,
            q,
            f: path.force.clone(),
            hessians,
            provenance: Provenance::Carried,
        })
    }
}

/// A surface next to one path: the energy and the forces on it and the Hessians
/// between their points, to second order in the distance from the path.
struct Tube<'p, P> {
    surface: &'p mut P,
    centre: &'p Centre,
    table: HessianTable,
    /// The geometry of the last product and its Hessian.
    at: Vec<f64>,
    hessian: Vec<f64>,
}

impl<'p, P: Pes> Tube<'p, P> {
    fn new(surface: &'p mut P, centre: &'p Centre, table: HessianTable) -> Self {
        Self {
            surface,
            centre,
            table,
            at: Vec::new(),
            hessian: Vec::new(),
        }
    }

    fn own_orbit(
        mut self,
        system: &ColdSystem<'_>,
        beta: f64,
        beta_c: f64,
        options: ColdOptions<'_>,
    ) -> Result<(OwnOrbit, ColdRate), SiError> {
        let d = self.centre.root.len();
        let seed: Vec<f64> = (self.centre.coeff.iter())
            .zip(self.centre.root.iter().cycle())
            .map(|(c, root)| c / root)
            .collect();
        let count = seed.len() / d;
        let ignore = |_: &[f64], _: usize, _: ChirpMap| Ok(());
        let rate =
            cold_ln_kappa_from_uniform(&mut self, system, beta, options, &seed, count, ignore)?;
        let own = OwnOrbit::new(&mut self, system, beta, beta_c, &rate)?;
        Ok((own, rate))
    }

    /// Energy above the saddle, gradient and Hessian at `x`, mass weighted.
    fn read(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let centre = self.centre;
        let d = centre.root.len();
        if x == centre.x_ts {
            self.hessian.clone_from(&centre.top);
            self.at = x.to_vec();
            return Ok((0.0, vec![0.0; d]));
        }
        let q: Vec<f64> = x
            .iter()
            .zip(&centre.root)
            .map(|(x, root)| x * root)
            .collect();
        let place = centre.locate(&q).ok_or_else(|| {
            SiError::runtime("the rate asks for a geometry away from the orbit near the crossover")
        })?;
        self.hessian = self.table.at(place)?;
        self.at = x.to_vec();
        let phi = centre.angle(place);
        let on_path = series(&centre.coeff, d, phi);
        let off: Vec<f64> = q.iter().zip(&on_path).map(|(q, p)| q - p).collect();
        let mut gradient = series(&centre.force, d, phi);
        let mut energy = series(&centre.energy, 1, phi)[0];
        for a in 0..d {
            let change = dot2(&self.hessian[a * d..(a + 1) * d], &off);
            energy += off[a] * (gradient[a] + 0.5 * change);
            gradient[a] += change;
        }
        Ok((energy, gradient))
    }
}

impl<P: Pes> Pes for Tube<'_, P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.try_evaluate(xs, n_geom, n_dof, deriv)
            .unwrap_or_else(|_| PesDeriv {
                energy: vec![f64::NAN; n_geom],
                gradient: (deriv > 0).then(|| vec![f64::NAN; n_geom * n_dof]),
                hessian: None,
            })
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        let mut energies = Vec::with_capacity(n_geom);
        let mut gradients = Vec::with_capacity(n_geom * n_dof);
        for x in xs.chunks_exact(n_dof).take(n_geom) {
            let (energy, gradient) = self.read(x)?;
            energies.push(energy + self.centre.e_ts);
            gradients.extend(gradient.iter().zip(&self.centre.root).map(|(g, m)| g * m));
        }
        Ok(PesDeriv {
            energy: energies,
            gradient: (deriv > 0).then_some(gradients),
            hessian: None,
        })
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        if self.at != x {
            self.read(x)?;
        }
        let root = &self.centre.root;
        let weighted: Vec<f64> = v.iter().zip(root).map(|(v, root)| v * root).collect();
        Ok((self.hessian.chunks_exact(v.len()).zip(root))
            .map(|(row, root)| root * dot2(row, &weighted))
            .collect())
    }

    fn check_orbit(&mut self, at: &dyn Fn(f64) -> Vec<f64>) -> Result<(), SiError> {
        self.surface.check_orbit(at)
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn curvature_without_surface_calls(&self) -> bool {
        true
    }

    fn values_without_surface_calls(&self) -> bool {
        true
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.surface.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.surface.periodic()
    }
}
