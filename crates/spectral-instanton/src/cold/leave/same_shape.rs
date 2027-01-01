//! The bend of an orbit that is as straight, or as bent, as its saddle.
//!
//! Near the temperature where an orbit straightens its harmonic rate is too high
//! whatever the shape of the saddle is, see [`super::straighten`]. The integral
//! over the bend is the same here, but such orbits are common and most are far
//! from straightening. So the bend is read from the Hessians that the rate has
//! already:
//!
//! * A bent orbit has the action that its bend saves in its own second
//!   variation. This makes no call of the surface.
//! * The second variation of a straight orbit has no term between a bend and a
//!   change along the line. The bend is the softest mode of the first part. Its
//!   anharmonic term needs the gradients along bent paths. One of them shows whether
//!   the shift can matter, with the answer along the line to second order. Where it
//!   can, [`searched_shift`] finds the bent paths at rest. A cold orbit has a soft
//!   change along its line that leads through a curved valley, so the answer to
//!   second order can be far too long there.

use super::super::{averaged_inertia, mass_scaled, project, rigid_basis, RotorKind};
use super::straighten::{
    across_line, bent_shift, searched_shift, straight_shift, Bend, Known, TimeMetric,
};
use super::*;

/// Largest least moment of inertia of an orbit near a line, over its largest.
const NEAR_A_LINE: f64 = 0.05;

/// Largest displacement of an atom in bohr, where the harmonic action has risen by
/// one, of a bend that is stiff. Up to there the integral moved no `ln κ` of 200
/// molecules by more than 0.1.
const STIFF: f64 = 0.3;

/// Largest part of the length of an orbit in the upper half of its cosines, and
/// fewest cosines, for a bend on the lower half alone.
const DROPPED: f64 = 0.01;
const FEWEST: usize = 8;

/// Bent paths at which the forces are looked at before the search for the paths at
/// rest.
const LOOKS: usize = 3;

/// Largest displacement of an atom in bohr at the first of them.
const FIRST_LOOK: f64 = 0.5;

/// Largest action that the answer along the line may take away. The answer is of
/// second order in the bend, and holds up to there.
const TRUSTED: f64 = 0.5;

/// Longest move of an atom in bohr in one mode of that answer.
const SHORT: f64 = 0.1;

/// A shift from such a look may be off by this factor.
const ROUGH: f64 = 2.0;

/// Whether the orbit at `coeff` is that of a free molecule and so near a line that
/// a bend can straighten it. This makes no call of the surface.
pub(crate) fn is_near_a_line<P: Pes>(
    pes: &P,
    system: &ColdSystem<'_>,
    beta: f64,
    coeff: &[f64],
    k_count: usize,
    map: ChirpMap,
) -> Result<bool, SiError> {
    if system_rotor_for(pes, system)?.is_none() {
        return Ok(false);
    }
    let masses = system.masses;
    let grid = ChirpGrid::new(map, beta, dealias_m(k_count))?;
    let path = chirp::grid_series(coeff, k_count, masses.len(), &grid, 0)?;
    let (moments, _) = moments_of(&path, &grid, masses, beta)?;
    Ok(moments[0] <= NEAR_A_LINE * moments[2])
}

/// The mean moments of inertia of the path, the one about its line first.
fn moments_of(
    path: &[f64],
    grid: &ChirpGrid,
    masses: &[f64],
    beta: f64,
) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let (inertia, _) = averaged_inertia(path, grid, masses, 0.5 * beta)?;
    linalg::eigh(&inertia, 3)
}

/// What the integral over the bend adds to the harmonic `ln κ` of the orbit at
/// `coeff`, or `None` where no bend is soft. The orbit has the shape of the saddle.
/// `hessians` are those of the surface at the nodes, and are measured where there
/// are none. A shift that is clearly below `enough` is only a rough one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn soft_bend_shift<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    coeff: &[f64],
    k_count: usize,
    map: ChirpMap,
    hessians: Option<&NodalCurvature>,
    enough: f64,
) -> Result<Option<f64>, SiError> {
    let Some(rotor) = system_rotor_for(pes, system)? else {
        return Ok(None);
    };
    let masses = system.masses;
    let whole = ChirpGrid::new(map, beta, dealias_m(k_count))?;
    let (coeff, k_count, grid) = match lower_half(coeff, k_count, masses, &whole)? {
        Some((coeff, k_count, grid)) => (coeff, k_count, grid),
        None => (coeff, k_count, whole.clone()),
    };
    let fewer = hessians
        .filter(|known| known.hessians.len() == whole.nodes() && grid.nodes() < whole.nodes())
        .map(NodalCurvature::every_second);
    let hessians = fewer.as_ref().or(hessians);
    let path = chirp::grid_series(coeff, k_count, masses.len(), &grid, 0)?;
    let (moments, axes) = moments_of(&path, &grid, masses, beta)?;
    if moments[0] > NEAR_A_LINE * moments[2] {
        return Ok(None);
    }
    pes.set_phase(Phase::Orbit);
    let mut counter = CallCounter::default();
    let hessians = hessians.filter(|known| known.hessians.len() == grid.nodes());
    let measured = match hessians {
        Some(_) => None,
        None => {
            let gradient = pes.evaluate(&path, grid.nodes(), masses.len(), 1).gradient;
            let gradient =
                gradient.ok_or_else(|| SiError::runtime("the surface returned no gradient"))?;
            let molecule = system.molecule;
            Some(NodalCurvature::measured(
                pes,
                masses,
                molecule,
                &path,
                &gradient,
                &mut counter,
            )?)
        }
    };
    let motion = system_motion(system)?;
    let rigid = rigid_basis(coeff, k_count, masses, motion, Some(&rotor))?;
    let hessians = (hessians.or(measured.as_ref()))
        .ok_or_else(|| SiError::runtime("the orbit has no Hessians at its nodes"))?;
    let nodes = (&grid, &path[..], &rigid[..]);
    let variation = Variation::of(pes, masses, nodes, Some(hessians), k_count)?;
    let orbit = Orbit {
        system,
        coeff,
        k_count,
        grid,
        rigid,
    };
    let along = [0, 3, 6].map(|row| axes[row]);
    let across = [2, 5, 8].map(|row| axes[row]);
    match rotor.kind {
        RotorKind::Nonlinear => orbit.of_bent_orbit(&variation, along).map(Some),
        RotorKind::Linear => {
            let plane = Plane { along, across };
            orbit.of_straight_orbit(pes, &variation, hessians, plane, enough)
        }
    }
}

/// The coefficients of an orbit on fewer cosines, their number and their grid.
type Shorter<'a> = (&'a [f64], usize, ChirpGrid);

/// The orbit on the lower half of its cosines, with their grid, where the upper half
/// moves it by less than [`DROPPED`] of its length. That grid has every second node
/// of `whole`, and a rate often has the Hessians only there.
fn lower_half<'a>(
    coeff: &'a [f64],
    k_count: usize,
    masses: &[f64],
    whole: &ChirpGrid,
) -> Result<Option<Shorter<'a>>, SiError> {
    let (half, d) = (k_count / 2, masses.len());
    if 2 * half != k_count || half < FEWEST {
        return Ok(None);
    }
    let grid = ChirpGrid::new(whole.map, whole.beta, dealias_m(half))?;
    let length = |part: &[f64]| -> f64 {
        (part.chunks_exact(d))
            .flat_map(|row| row.iter().zip(masses))
            .map(|(value, mass)| mass * value * value)
            .sum()
    };
    let few = 2 * grid.m == whole.m
        && length(&coeff[half * d..]) <= DROPPED * DROPPED * length(&coeff[d..]);
    Ok(few.then_some((&coeff[..half * d], half, grid)))
}

struct Orbit<'a, 's> {
    system: &'a ColdSystem<'s>,
    coeff: &'a [f64],
    k_count: usize,
    grid: ChirpGrid,
    rigid: Vec<Vec<f64>>,
}

impl Orbit<'_, '_> {
    fn metric(&self) -> Result<TimeMetric, SiError> {
        TimeMetric::of(self.k_count, &self.grid)
    }

    /// `change` without the rigid motions of the orbit.
    fn free(&self, mut change: Vec<f64>) -> Vec<f64> {
        project(&mut change, &self.rigid);
        change
    }

    fn of_bent_orbit(&self, variation: &Variation, line: [f64; 3]) -> Result<f64, SiError> {
        let masses = self.system.masses;
        let bent = across_line(masses, &self.weighted(), line);
        let mut bend = self.free(self.metric()?.times(&bent));
        scale_to_one(&mut bend);
        let give = dot(
            &bend,
            &linalg::solve(&variation.matrix, variation.n, &bend)?,
        );
        bent_shift(dot(&bend, &bent), give)
    }

    fn weighted(&self) -> Vec<f64> {
        let roots: Vec<f64> = self.system.masses.iter().map(|mass| mass.sqrt()).collect();
        let mut coeff = self.coeff.to_vec();
        for row in coeff.chunks_exact_mut(roots.len()) {
            for (value, root) in row.iter_mut().zip(&roots) {
                *value *= root;
            }
        }
        coeff
    }

    fn of_straight_orbit<P: Pes>(
        &self,
        pes: &mut P,
        variation: &Variation,
        hessians: &NodalCurvature,
        plane: Plane,
        enough: f64,
    ) -> Result<Option<f64>, SiError> {
        let Some(bend) = self.softest_bend(variation, plane.across)? else {
            return Ok(None);
        };
        let a = bend.curvature;
        let harmonic = (2.0 / a).sqrt();
        let farthest = self.farthest(&bend.tangent)?;
        if harmonic * farthest <= STIFF {
            return Ok(None);
        }
        let grid = ChirpGrid::new(self.grid.map, self.grid.beta, self.k_count)?;
        let order = variation.n / 3;
        let stretches = Variation {
            n: order,
            matrix: restricted(&variation.matrix, variation.n, plane.along),
        }
        .modes()?;
        let mut amplitude = harmonic.min(FIRST_LOOK / farthest);
        let mut answer = Vec::new();
        for _ in 0..LOOKS {
            let force = self.force(pes, &grid, &scaled(&bend.tangent, amplitude))?;
            let along = part(&force, plane.along);
            answer = vec![0.0; order];
            // The action that the answer takes away, and what a mode that is too
            // soft for an answer may add.
            let (mut gain, mut open) = (0.0, 0.0);
            for (mode, &value) in stretches.values.iter().enumerate() {
                let vector = stretches.vector(mode);
                let pull = dot(&vector, &along);
                let mut length = -pull / value;
                let longest = SHORT / self.farthest(&lifted(&vector, plane.along))?;
                if length.abs() > longest {
                    length = longest.copysign(length);
                    if value < 0.0 {
                        open += 0.5 * (pull * length).abs();
                    }
                } else {
                    gain += 0.5 * pull * pull / value;
                }
                for (slot, part) in answer.iter_mut().zip(&vector) {
                    *slot += length * part;
                }
            }
            // It goes with the fourth power of the amplitude.
            let by = rgsafemath_core::pow_certified(TRUSTED / gain.abs(), 0.25);
            if by < 1.0 {
                amplitude *= by.min(0.8);
                continue;
            }
            let b = (dot(&bend.tangent, &force) - a * amplitude) / (4.0 * amplitude.powi(3))
                + (open - gain) / amplitude.powi(4);
            let rough = straight_shift(a, b).ok();
            if let Some(rough) = rough.filter(|rough| ROUGH * rough.abs() < enough) {
                return Ok(Some(rough));
            }
            break;
        }
        let known = Known {
            hessians,
            amplitude,
            answer: lifted(&answer, plane.along),
            enough,
            bend,
        };
        let (coeff, k_count, map) = (self.coeff, self.k_count, self.grid.map);
        searched_shift(
            pes,
            self.system,
            self.grid.beta,
            coeff,
            k_count,
            map,
            None,
            Some(known),
        )
    }

    /// The force on the orbit after the change `change`, by the weighted
    /// coefficients.
    fn force<P: Pes>(
        &self,
        pes: &mut P,
        grid: &ChirpGrid,
        change: &[f64],
    ) -> Result<Vec<f64>, SiError> {
        let masses = self.system.masses;
        let mut coeff = self.coeff.to_vec();
        for (value, change) in coeff.iter_mut().zip(mass_scaled(change, masses)) {
            *value += change;
        }
        let eval = chirp::evaluate(
            &coeff,
            self.k_count,
            masses,
            grid,
            self.system.e_ts,
            pes,
            &mut CallCounter::default(),
        )?;
        Ok(self.free(mass_scaled(&eval.residual, masses)))
    }

    /// How far the change `change` moves an atom at most.
    fn farthest(&self, change: &[f64]) -> Result<f64, SiError> {
        let masses = self.system.masses;
        let change = mass_scaled(change, masses);
        let (k, grid) = (self.k_count, &self.grid);
        let path = chirp::grid_series(&change, k, masses.len(), grid, 0)?;
        Ok(path.chunks_exact(3).map(norm).fold(0.0, f64::max))
    }

    /// The softest bend in the direction `across`. The coefficients of the cosines
    /// have no metric of their own, and in theirs the softest mode is a mixture
    /// with stiffer bends.
    fn softest_bend(
        &self,
        variation: &Variation,
        across: [f64; 3],
    ) -> Result<Option<Bend>, SiError> {
        let metric = self.metric()?;
        let (root, inverse) = (metric.power(0.5)?, metric.power(-0.5)?);
        let n = variation.n;
        let mut matrix = project_symmetric(&variation.matrix, n, &self.rigid);
        let rigid: Vec<_> = (self.rigid.iter())
            .map(|rigid| metric.times(rigid))
            .collect();
        raise(&mut matrix, &rigid);
        let n = n / 3;
        let bends = Variation {
            n,
            matrix: inverse.on_both_sides(restricted(&matrix, 3 * n, across), n),
        };
        let modes = bends.modes()?;
        let Some(mode) = modes.softest() else {
            return Ok(None);
        };
        let vector = modes.vector(mode);
        // The amplitude is the part of the change along this unit vector.
        let mut held = lifted(&root.times(&vector), across);
        let length = norm(&held);
        scale_to_one(&mut held);
        let change = lifted(&inverse.times(&vector), across);
        Ok(Some(Bend {
            curvature: modes.values[mode] * length * length,
            tangent: scaled(&self.free(change), length),
            held,
        }))
    }
}

/// The plane of a bend.
#[derive(Clone, Copy)]
struct Plane {
    along: [f64; 3],
    across: [f64; 3],
}

/// The components of the atoms along `axis`.
fn part(change: &[f64], axis: [f64; 3]) -> Vec<f64> {
    change
        .chunks_exact(3)
        .map(|atom| dot(atom, &axis))
        .collect()
}

fn lifted(part: &[f64], axis: [f64; 3]) -> Vec<f64> {
    part.iter()
        .flat_map(|value| axis.map(|axis| value * axis))
        .collect()
}

/// The block of the symmetric `matrix` for changes along `axis`.
fn restricted(matrix: &[f64], n: usize, axis: [f64; 3]) -> Vec<f64> {
    let mut out = Vec::with_capacity(n * n / 9);
    for rows in matrix.chunks_exact(3 * n) {
        for column in (0..n).step_by(3) {
            let entry = |row: usize| dot(&rows[row * n + column..][..3], &axis);
            out.push(dot(&[0, 1, 2].map(entry), &axis));
        }
    }
    out
}
