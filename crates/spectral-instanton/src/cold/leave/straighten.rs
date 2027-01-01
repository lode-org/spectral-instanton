//! The bend of an orbit next to the temperature at which it straightens.
//!
//! The rate of a bent orbit has a Gaussian factor for the angle of the bend and
//! that of a straight one two of them for its two directions. Both are infinite
//! where the bent orbit becomes straight, although the integral over the bend is
//! not. Along the bend, with everything else relaxed, the action is
//! `S₀ + a r² / 2 + b r⁴` with the amplitude `r` in two directions. The integral
//! of `exp(−S)` over that plane is known, and with `D = a² / (16 b)` it is
//!
//! * `(1 + erf √D) / 2` times the rate of the bent orbit, where `a < 0` and `D`
//!   is the action that the bend saves,
//! * `√(π D) exp(D) erfc √D` times the rate of the straight orbit, where
//!   `a > 0`.
//!
//! The first lies between one half and one. Neither has a term of its own for
//! how the other modes change along the bend, so the size of the correction is
//! also its error.

use std::f64::consts::PI;

use super::super::{averaged_inertia, nearly_straight, orbit_kind, ColdRotors};
use super::super::{KnownShape, RotorKind};
use super::*;
use crate::line::MolecularLine;

/// Smallest share of a mode across the line of a straight orbit that makes it a
/// bend.
const ACROSS: f64 = 0.5;

/// The action along the bend is measured this close to the amplitude at which it
/// has risen by one, as a part of that amplitude.
const NEAR_ONE: f64 = 0.2;

/// A shift from a bend that is still short may be off by this factor.
const CLEARLY: f64 = 1.5;

/// Largest change of the shift from one amplitude to the next that settles it where
/// no path with a longer bend is found.
const SETTLED: f64 = 0.1;

/// Length of a step below which a path at a given bend counts as at rest, for a
/// straight orbit beside a straight saddle. It enters the action by its square.
const NEARLY: f64 = 0.01;

/// Largest shift of a bend whose action grows slower than a harmonic one. The
/// integral then has no value of its own, and only its first order is taken.
const FIRST_ORDER: f64 = 0.3;

/// Whether the orbit at `coeff` can be straight beside a bent saddle, or bent beside
/// a straight one. This makes no call of the surface, so it leaves open whether noise
/// of the forces bends the orbit where its rate does not say so: `linear` is
/// [`ColdRate::linear`].
pub(crate) fn may_have_another_shape<P: Pes>(
    pes: &P,
    system: &ColdSystem<'_>,
    beta: f64,
    coeff: &[f64],
    k_count: usize,
    map: ChirpMap,
    linear: Option<bool>,
) -> Result<bool, SiError> {
    let Some(rotor) = system_rotor_for(pes, system)? else {
        return Ok(false);
    };
    if linear.is_some_and(|linear| linear != (rotor.kind == RotorKind::Linear)) {
        return Ok(true);
    }
    let masses = system.masses;
    let grid = ChirpGrid::new(map, beta, dealias_m(k_count))?;
    let path = chirp::grid_series(coeff, k_count, masses.len(), &grid, 0)?;
    if orbit_kind(&path, masses)? != rotor.kind {
        return Ok(true);
    }
    let (inertia, _) = averaged_inertia(&path, &grid, masses, 0.5 * beta)?;
    let (moments, _) = linalg::eigh(&inertia, 3)?;
    Ok(rotor.kind == RotorKind::Nonlinear && nearly_straight(moments[0], moments[2]))
}

/// What the integral over the bend adds to the harmonic `ln κ` of the orbit at
/// `coeff`, or `None` where the orbit has the shape of its saddle. Its rate says
/// whether it is `linear`.
pub(crate) fn straightening_shift<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    coeff: &[f64],
    k_count: usize,
    map: ChirpMap,
    linear: Option<bool>,
) -> Result<Option<f64>, SiError> {
    searched_shift(pes, system, beta, coeff, k_count, map, linear, None)
}

/// [`straightening_shift`], and with `known` the one of a straight orbit beside a
/// straight saddle.
pub(super) fn searched_shift<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    coeff: &[f64],
    k_count: usize,
    map: ChirpMap,
    linear: Option<bool>,
    known: Option<Known<'_>>,
) -> Result<Option<f64>, SiError> {
    let saddle_rotor = system_rotor_for(pes, system)?
        .ok_or_else(|| SiError::value("only a molecule straightens"))?;
    let masses = system.masses;
    let found = crossover(pes, system)?;
    pes.set_phase(Phase::Orbit);
    let mut rotor = saddle_rotor.allowing(ColdRotors::Any, &found.saddle);
    let mut coeff = coeff.to_vec();
    match linear {
        // The search below bends the path, so its shape is not fixed.
        Some(true) => put_on_its_line(&mut coeff, masses, beta, k_count, map)?,
        Some(false) => {
            rotor.shape = Some(KnownShape::Bent {
                error: 0.0,
                force: 0.0,
            })
        }
        None => {}
    }
    let mut machine = machine(pes, system, &found.saddle, rotor.into(), found.omega_b);
    let point = Point {
        coeff,
        k_count,
        lam: beta.ln(),
        map,
        beta_exact: None,
    };
    let local = machine.local(&point)?;
    let kind = match (&local.rotor, &known) {
        (Some(own), _) => own.kind,
        (None, Some(_)) => RotorKind::Linear,
        (None, None) => return Ok(None),
    };
    let (inertia, _) = averaged_inertia(&local.eval.path, &local.grid, masses, 0.5 * beta)?;
    // The least moment of inertia is the one about the line.
    let (_, axes) = linalg::eigh(&inertia, 3)?;
    let line = [axes[0], axes[3], axes[6]];
    let mut search = Search {
        machine: &mut machine,
        point,
        local,
        unit: (2.0 / found.omega_b).sqrt(),
        bend: false,
        paths: 0,
    };
    if let Some(known) = known {
        search.know(known.hessians);
        return search.of_known_bend(known).map(Some);
    }
    search.measure()?;
    match kind {
        RotorKind::Nonlinear => search.of_bent_orbit(line),
        RotorKind::Linear => search.of_straight_orbit(line),
    }
    .map(Some)
}

/// The part of a change of the path across `line`, about the centre of mass.
pub(super) fn across_line(masses: &[f64], change: &[f64], line: [f64; 3]) -> Vec<f64> {
    let d = masses.len();
    let total: f64 = masses.iter().step_by(3).sum();
    let mut across = change.to_vec();
    for row in across.chunks_exact_mut(d) {
        for axis in 0..3 {
            let centre = (axis..d)
                .step_by(3)
                .map(|at| masses[at].sqrt() * row[at])
                .sum::<f64>()
                / total;
            for at in (axis..d).step_by(3) {
                row[at] -= masses[at].sqrt() * centre;
            }
        }
        for atom in row.chunks_exact_mut(3) {
            let along = dot(atom, &line);
            for (slot, axis) in atom.iter_mut().zip(line) {
                *slot -= along * axis;
            }
        }
    }
    across
}

/// Takes the bend from the coefficients of a straight orbit, where it is more than
/// rounding.
fn put_on_its_line(
    coeff: &mut [f64],
    masses: &[f64],
    beta: f64,
    k_count: usize,
    map: ChirpMap,
) -> Result<(), SiError> {
    let d = masses.len();
    let grid = ChirpGrid::new(map, beta, dealias_m(k_count))?;
    let path = chirp::grid_series(coeff, k_count, d, &grid, 0)?;
    let (inertia, _) = averaged_inertia(&path, &grid, masses, 0.5 * beta)?;
    let (moments, _) = linalg::eigh(&inertia, 3)?;
    if !nearly_straight(moments[0], moments[2]) {
        let line = MolecularLine::through(&path)?;
        let (place, swing) = coeff.split_at_mut(d);
        line.collect(place);
        line.align(swing);
    }
    Ok(())
}

/// `ln[(1 + erf √D) / 2]`.
fn half_of_a_well(saved: f64) -> f64 {
    (-0.5 * libm::erfc(saved.sqrt())).ln_1p()
}

/// The shift of a bent orbit with this `amplitude` of its bend and `give`, the
/// inverse of the curvature along it with all else relaxed.
///
/// The orbit lies at the minimum `r² = −a / (4 b)` of the action, where the
/// curvature is `−2 a`. The action that it saves is an eighth of that curvature
/// times `r²`.
pub(super) fn bent_shift(amplitude: f64, give: f64) -> Result<f64, SiError> {
    if !(give > 0.0 && give.is_finite()) {
        return Err(SiError::runtime(
            "the action of the bent orbit has no minimum along the bend",
        ));
    }
    Ok(half_of_a_well(amplitude * amplitude / (8.0 * give)))
}

/// The amplitude at which the action `a r² / 2 + b r⁴` has risen by one, or the
/// one without `b` where it never does.
fn risen_by_one(a: f64, b: f64) -> f64 {
    (2.0 / (0.5 * a + (0.25 * a * a + 4.0 * b).max(0.0).sqrt())).sqrt()
}

/// `ln[√(π D) exp(D) erfc √D]` for the action `a r² / 2 + b r⁴`.
pub(super) fn straight_shift(a: f64, b: f64) -> Result<f64, SiError> {
    // −1 / (2 D), the first order in `b`.
    let first = -8.0 * b / (a * a);
    if b <= 0.0 {
        return if first <= FIRST_ORDER {
            Ok(first)
        } else {
            Err(SiError::runtime(
                "the action along the bend of the straight orbit grows slower than a harmonic one, \
                 so a bent orbit with a smaller action can lie beside it",
            ))
        };
    }
    let ratio = a * a / (16.0 * b);
    Ok(0.5 * (PI * ratio).ln() + crate::soft_mode::ln_erfcx(ratio.sqrt())?)
}

impl<P: Pes> Search<'_, '_, '_, '_, P> {
    fn of_bent_orbit(&mut self, line: [f64; 3]) -> Result<f64, SiError> {
        let path = self.machine.weighted(&self.point.coeff, self.point.k_count);
        let bent = across_line(self.machine.system.masses, &path, line);
        let bend = self.across_rigid(&self.time_metric()?.times(&bent));
        let amplitude = dot(&bend, &bent);
        let modes = self.variation()?.modes()?;
        // With everything else relaxed, the inverse curvature is that part of
        // the inverse.
        let give: f64 = (modes.along(&bend).iter().zip(&modes.values))
            .map(|(part, value)| part * part / value)
            .sum();
        bent_shift(amplitude, give)
    }

    /// The action is measured where it has risen by one, which is as far as the
    /// integral reaches. The way there starts with a short step: for a soft bend
    /// the harmonic length can lead far into another valley.
    fn of_straight_orbit(&mut self, line: [f64; 3]) -> Result<f64, SiError> {
        let Bend {
            curvature: a,
            held,
            mut tangent,
        } = self.softest_bend(line)?;
        let mut amplitude = 0.0;
        let mut step = (2.0 / a)
            .sqrt()
            .min(FIRST_STEP * self.unit / norm(&tangent));
        let mut longest = step;
        for _ in 0..PARTS {
            let before = self.at();
            self.go_to(self.moved(&scaled(&tangent, step)))?;
            let reach = PASSING + POOR * step.abs() * norm(&tangent) / self.unit;
            let Ok(there) = self.along_the_way(&held, reach) else {
                self.back_to(&before)?;
                step *= 0.5;
                longest = step.abs();
                continue;
            };
            amplitude += step;
            let along = dot(&there.tangent, &held);
            tangent = scaled(&there.tangent, 1.0 / along);
            let b = (there.slope / along - a * amplitude) / (4.0 * amplitude.powi(3));
            let risen = risen_by_one(a, b);
            if (risen - amplitude).abs() <= NEAR_ONE * risen {
                return straight_shift(a, b);
            }
            longest = longest.min(amplitude);
            step = (risen - amplitude).clamp(-0.5 * longest, longest);
            longest *= 2.0;
        }
        Err(SiError::runtime(
            "no path beside the straight orbit is stationary at a given bend",
        ))
    }

    /// [`Self::of_straight_orbit`] from a first bent path. The lengths along the line
    /// start with the square `u = r²` of the amplitude. Each next path starts from the
    /// parabola in `u` that has the last path and its change there.
    fn of_known_bend(&mut self, known: Known<'_>) -> Result<f64, SiError> {
        let Bend {
            curvature: a,
            held,
            tangent,
        } = known.bend;
        let orbit = self.point.clone();
        let mut last = Lengths {
            amplitude: 0.0,
            at: vec![0.0; held.len()],
            first: scaled(&known.answer, known.amplitude.powi(-2)),
            second: vec![0.0; held.len()],
        };
        let mut amplitude = known.amplitude;
        let mut longest = f64::INFINITY;
        let (mut shift, mut settled) = (None, false);
        for _ in 0..PARTS {
            let curvature = self.local.curvature.clone();
            let change: Vec<f64> = (tangent.iter().zip(last.at_amplitude(amplitude)))
                .map(|(bend, line)| amplitude * bend + line)
                .collect();
            self.point.clone_from(&orbit);
            self.go_to(self.moved(&change))?;
            let from = self.point.clone();
            let step = amplitude - last.amplitude;
            let reach = PASSING + POOR * step.abs() * norm(&tangent) / self.unit;
            let modes = self.correct(NEARLY, Some(&held));
            let there = modes.is_ok_and(|modes| modes.negative().len() == 1)
                && norm(&self.change_from(&from)) / self.unit <= reach;
            if !there {
                // The jump of a cold orbit moves almost freely. In a short basis its
                // curvature can then have the wrong sign, and no longer bend is found.
                if let (true, Some(shift)) = (settled, shift) {
                    return Ok(shift);
                }
                self.machine.reference.clone_from(&curvature);
                self.local.curvature = curvature;
                longest = 0.5 * step.abs();
                amplitude = last.amplitude + 0.5 * step;
                continue;
            }
            // The force is along the direction that is held, less its rigid motions.
            let mut free = held.clone();
            self.local
                .rigid
                .iter()
                .for_each(|rigid| remove(&mut free, rigid));
            let slope = dot(&free, &self.local.rq) / dot(&free, &free);
            let b = (slope - a * amplitude) / (4.0 * amplitude.powi(3));
            let risen = risen_by_one(a, b);
            if (risen - amplitude).abs() <= NEAR_ONE * risen {
                return straight_shift(a, b);
            }
            let next = straight_shift(a, b).ok();
            settled = (next.zip(shift))
                .is_some_and(|(next, last): (f64, f64)| (next - last).abs() <= SETTLED);
            shift = next;
            if let Some(small) = next.filter(|next| CLEARLY * next.abs() < known.enough) {
                return Ok(small);
            }
            self.measure()?;
            let (there, _) = self.amplitude(&held)?;
            let along = dot(&there.tangent, &held);
            let at: Vec<f64> = (self.change_from(&orbit).iter().zip(&tangent))
                .map(|(moved, bend)| moved - amplitude * bend)
                .collect();
            let first: Vec<f64> = (there.tangent.iter().zip(&tangent))
                .map(|(there, bend)| (there / along - bend) / (2.0 * amplitude))
                .collect();
            let u = amplitude * amplitude;
            let second = (first.iter().zip(&at))
                .map(|(first, at)| (first * u - at) / (u * u))
                .collect();
            last = Lengths {
                amplitude,
                at,
                first,
                second,
            };
            longest = (2.0 * longest).min(amplitude);
            amplitude += (risen - amplitude).clamp(-0.5 * amplitude, longest);
        }
        Err(SiError::runtime(
            "no path beside the straight orbit is stationary at a given bend",
        ))
    }

    /// The change of the path since `before`, in mass-weighted coefficients.
    fn change_from(&self, before: &Point) -> Vec<f64> {
        let moved: Vec<f64> = (self.point.coeff.iter().zip(&before.coeff))
            .map(|(to, from)| to - from)
            .collect();
        self.machine.weighted(&moved, before.k_count)
    }

    /// The product `∫ u(τ) v(τ) dτ` of two changes of the path.
    fn time_metric(&self) -> Result<TimeMetric, SiError> {
        TimeMetric::of(self.point.k_count, &self.local.grid)
    }

    /// The softest bend of a straight orbit. The coefficients of the cosines have
    /// no metric of their own, and in theirs the softest mode is a mixture with
    /// stiffer bends.
    fn softest_bend(&mut self, line: [f64; 3]) -> Result<Bend, SiError> {
        let metric = self.time_metric()?;
        let (root, inverse) = (metric.power(0.5)?, metric.power(-0.5)?);
        let Variation { n, matrix } = self.variation()?;
        let mut matrix = project_symmetric(&matrix, n, &self.local.rigid);
        let rigid: Vec<_> = (self.local.rigid.iter())
            .map(|rigid| metric.times(rigid))
            .collect();
        raise(&mut matrix, &rigid);
        let matrix = inverse.on_both_sides(matrix, n);
        let modes = Variation { n, matrix }.modes()?;
        for (mode, &value) in modes.values.iter().enumerate() {
            let vector = modes.vector(mode);
            let mut change = inverse.times(&vector);
            let across = across_line(self.machine.system.masses, &change, line);
            if value <= 0.0 || dot(&across, &metric.times(&across)) < ACROSS {
                continue;
            }
            let mut held = root.times(&vector);
            let length = norm(&held);
            scale_to_one(&mut held);
            for rigid in &self.local.rigid {
                remove(&mut change, rigid);
            }
            return Ok(Bend {
                curvature: value * length * length,
                held,
                tangent: scaled(&change, length),
            });
        }
        Err(SiError::runtime("the straight orbit has no stable bend"))
    }
}

/// The bend of a straight orbit with the amplitude `r = held · change`.
pub(super) struct Bend {
    /// Of the action by `r`, with all else relaxed.
    pub curvature: f64,
    pub held: Vec<f64>,
    /// Change of the relaxed path for one unit of `r`.
    pub tangent: Vec<f64>,
}

/// The lengths along the line of a bent path, and their first two derivatives by the
/// square of its amplitude, the second halved.
struct Lengths {
    amplitude: f64,
    at: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
}

impl Lengths {
    fn at_amplitude(&self, amplitude: f64) -> Vec<f64> {
        let by = amplitude * amplitude - self.amplitude * self.amplitude;
        (self.at.iter().zip(&self.first).zip(&self.second))
            .map(|((at, first), second)| at + by * (first + by * second))
            .collect()
    }
}

/// What is known of a straight orbit before the search for bent paths.
pub(super) struct Known<'a> {
    /// Those of the surface at the nodes of the orbit.
    pub hessians: &'a NodalCurvature,
    pub bend: Bend,
    pub amplitude: f64,
    /// What a bend of this amplitude changes along the line.
    pub answer: Vec<f64>,
    /// A shift that is clearly below this one need not be exact.
    pub enough: f64,
}

/// A symmetric matrix over the cosines, the same for every coordinate.
pub(super) struct TimeMetric {
    k: usize,
    gram: Vec<f64>,
}

impl TimeMetric {
    /// The product `∫ u(τ) v(τ) dτ` of two changes of a path.
    pub(super) fn of(k: usize, grid: &ChirpGrid) -> Result<Self, SiError> {
        let (_, gram) = chirp::gram_matrices(k, grid)?;
        Ok(Self { k, gram })
    }

    /// This times the symmetric `matrix` of order `n` times this.
    pub(super) fn on_both_sides(&self, mut matrix: Vec<f64>, n: usize) -> Vec<f64> {
        for _ in 0..2 {
            let rows: Vec<_> = matrix.chunks_exact(n).map(|row| self.times(row)).collect();
            matrix = (0..n * n).map(|at| rows[at % n][at / n]).collect();
        }
        matrix
    }

    pub(super) fn times(&self, vector: &[f64]) -> Vec<f64> {
        let d = vector.len() / self.k;
        let mut out = vec![0.0; vector.len()];
        for (slots, row) in out.chunks_exact_mut(d).zip(self.gram.chunks_exact(self.k)) {
            for (weight, part) in row.iter().zip(vector.chunks_exact(d)) {
                for (slot, value) in slots.iter_mut().zip(part) {
                    *slot += weight * value;
                }
            }
        }
        out
    }

    pub(super) fn power(&self, exponent: f64) -> Result<Self, SiError> {
        let k = self.k;
        let (values, vectors) = linalg::eigh(&self.gram, k)?;
        if values[0] <= 0.0 {
            return Err(SiError::runtime(
                "the cosines of the orbit are linearly dependent on its grid",
            ));
        }
        let powers: Vec<f64> = values.iter().map(|value| value.powf(exponent)).collect();
        let gram = (0..k * k)
            .map(|at| {
                let (a, b) = (&vectors[at / k * k..], &vectors[at % k * k..]);
                (0..k).map(|mode| a[mode] * powers[mode] * b[mode]).sum()
            })
            .collect();
        Ok(Self { k, gram })
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{found_or_on_the_surface, CountedPes};
    use super::*;
    use crate::cold::noise::tests::add_noise;
    use crate::orbit_hessians::Missed;
    use crate::pes::PesDeriv;

    /// `∫ exp(−a r² / 2 − b r⁴) r dr` from its definition.
    fn integral(a: f64, b: f64) -> f64 {
        let reach = 12.0 / b.powf(0.25);
        let steps = 200_000;
        let h = reach / steps as f64;
        (1..steps)
            .map(|step| {
                let r = step as f64 * h;
                (-0.5 * a * r * r - b * r.powi(4)).exp() * r * h
            })
            .sum()
    }

    #[test]
    fn both_shifts_are_the_integral_over_the_harmonic_form() -> Result<(), SiError> {
        for (a, b) in [(1.0, 0.3), (1.0, 0.01), (0.1, 0.5)] {
            let straight = (integral(a, b) * a).ln();
            assert!((straight_shift(a, b)? - straight).abs() < 1e-6, "{a} {b}");
            let (amplitude, saved) = ((a / (4.0 * b)).sqrt(), a * a / (16.0 * b));
            let harmonic = amplitude * (PI / a).sqrt() * saved.exp();
            let bent = (integral(-a, b) / harmonic).ln();
            assert!((half_of_a_well(saved) - bent).abs() < 1e-6, "{a} {b}");
        }
        Ok(())
    }

    #[test]
    fn a_bend_far_from_straightening_moves_nothing() -> Result<(), SiError> {
        assert!(half_of_a_well(40.0).abs() < 1e-17);
        assert!((half_of_a_well(0.0) + 2_f64.ln()).abs() < 1e-15);
        for b in [1e-6, -1e-6] {
            assert!((straight_shift(1.0, b)? + 8.0 * b).abs() < 1e-9);
        }
        assert!(straight_shift(1.0, -0.1).is_err());
        Ok(())
    }

    /// Three atoms in a row of which the light middle one moves over. The
    /// force along the bend is `first + second tanh²` with the way of that atom,
    /// so the saddle can be straight where the orbit is bent, or the other way
    /// round.
    struct Row {
        first: f64,
        second: f64,
        /// Typical error of a component of the gradient in hartree/bohr.
        noise: f64,
        /// Which draw of that error.
        seed: u32,
        /// Size of an error across the line that is the same at every geometry.
        push: f64,
        /// Whether the surface has no finite force where the atoms are on one line.
        lost_on_a_line: bool,
    }

    const PAIRS: [(usize, usize); 3] = [(0, 1), (1, 2), (0, 2)];

    impl Row {
        const BENDS: Self = Self {
            first: 0.02,
            second: -0.046,
            noise: 0.0,
            push: 0.0,
            lost_on_a_line: false,
            seed: 1,
        };
        const STRAIGHTENS: Self = Self {
            first: -0.01,
            second: 0.05,
            noise: 0.0,
            push: 0.0,
            lost_on_a_line: false,
            seed: 1,
        };

        fn saddle(&self) -> [f64; 9] {
            // The bend at which its force and that of its stiffness are equal.
            let half = 0.5 * (5.0 - (-self.first / 0.1).max(0.0));
            let off = (6.25 - half * half).sqrt();
            [0.0, 0.0, -half, off, 0.0, 0.0, 0.0, 0.0, half]
        }

        /// The energy, and its first and second derivatives by the distances.
        fn by_distance(&self, r: [f64; 3]) -> (f64, [f64; 3], [[f64; 3]; 3]) {
            let way = (0.5 * (r[0] - r[1])).tanh();
            let rise = 1.0 - way * way;
            let (stretch, bend) = (r[0] + r[1] - 5.0, r[0] + r[1] - r[2]);
            let soft = self.first + self.second * way * way;
            let energy = 0.02 * rise + 0.05 * stretch * stretch + soft * bend + 0.05 * bend * bend;
            let (d_way, d_stretch, d_bend) = (
                [0.5 * rise, -0.5 * rise, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 1.0, -1.0],
            );
            let along = -0.04 * way + 2.0 * self.second * way * bend;
            let along_twice = -0.04 + 2.0 * self.second * bend;
            let slopes = [0, 1, 2].map(|i| {
                along * d_way[i] + 0.1 * stretch * d_stretch[i] + (soft + 0.1 * bend) * d_bend[i]
            });
            let curvatures = [0, 1, 2].map(|i| {
                [0, 1, 2].map(|j| {
                    along_twice * d_way[i] * d_way[j]
                        - 2.0 * along * way / rise * d_way[i] * d_way[j]
                        + 0.1 * (d_stretch[i] * d_stretch[j] + d_bend[i] * d_bend[j])
                        + 2.0 * self.second * way * (d_way[i] * d_bend[j] + d_bend[i] * d_way[j])
                })
            });
            (energy, slopes, curvatures)
        }

        fn at(&self, x: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
            let apart = |x: &[f64], (i, j): (usize, usize)| {
                [0, 1, 2].map(|axis| x[3 * i + axis] - x[3 * j + axis])
            };
            let r = PAIRS.map(|pair| norm(&apart(x, pair)));
            let (energy, slopes, curvatures) = self.by_distance(r);
            let mut change = [0.0; 3];
            for (at, pair) in PAIRS.into_iter().enumerate() {
                change[at] = dot(&apart(x, pair), &apart(v, pair)) / r[at];
            }
            let (mut gradient, mut product) = (vec![0.0; 9], vec![0.0; 9]);
            for (at, pair) in PAIRS.into_iter().enumerate() {
                let (d, by) = (apart(x, pair), apart(v, pair));
                let pull = dot(&curvatures[at], &change);
                for axis in 0..3 {
                    let line = d[axis] / r[at];
                    let turned = (by[axis] - line * change[at]) / r[at];
                    let (g, h) = (slopes[at] * line, pull * line + slopes[at] * turned);
                    gradient[3 * pair.0 + axis] += g;
                    gradient[3 * pair.1 + axis] -= g;
                    product[3 * pair.0 + axis] += h;
                    product[3 * pair.1 + axis] -= h;
                }
            }
            (energy, gradient, product)
        }

        /// The rate at `ratio` times the crossover `β`, and what the bend moves.
        fn rate(&self, ratio: f64, rotors: ColdRotors) -> Result<(ColdRate, Option<f64>), SiError> {
            let (rate, shift) = self.rate_and_shift(ratio, rotors)?;
            Ok((rate, shift?))
        }

        #[allow(clippy::type_complexity)]
        fn rate_and_shift(
            &self,
            ratio: f64,
            rotors: ColdRotors,
        ) -> Result<(ColdRate, Result<Option<f64>, SiError>), SiError> {
            let masses = [12.0, 1.0, 12.0].map(|mass| [1822.89 * mass; 3]).concat();
            let x_ts = self.saddle();
            let system = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts: self.at(&x_ts, &[0.0; 9]).0,
                molecule: true,
                periodic: false,
            };
            let mut pes = Self { ..*self };
            let beta = ratio * crossover(&mut pes, &system)?.lam_c.exp();
            let mut orbit = None;
            let rate = found_or_on_the_surface(
                &mut pes,
                &system,
                beta,
                ColdOptions {
                    rotors,
                    ..ColdOptions::default()
                },
                Default::default(),
                Missed::Searched,
                |coeff, k_count, map| {
                    orbit = Some((coeff.to_vec(), k_count, map));
                    Ok(())
                },
            )?;
            let (coeff, k, map) = orbit.expect("the orbit of a rate");
            let linear = rate.linear;
            let shift = if may_have_another_shape(&pes, &system, beta, &coeff, k, map, linear)? {
                straightening_shift(&mut pes, &system, beta, &coeff, k, map, linear)
            } else {
                Ok(None)
            };
            Ok((rate, shift))
        }
    }

    impl Row {
        /// The rate of an orbit with the shape of its saddle, the shift of its bend where
        /// it matters and where it does not, and the forces that each took.
        fn soft_bend(
            &self,
            ratio: f64,
        ) -> Result<(f64, Option<f64>, Option<f64>, [u64; 2]), SiError> {
            let masses = [12.0, 1.0, 12.0].map(|mass| [1822.89 * mass; 3]).concat();
            let x_ts = self.saddle();
            let system = ColdSystem {
                masses: &masses,
                x_ts: &x_ts,
                e_ts: self.at(&x_ts, &[0.0; 9]).0,
                molecule: true,
                periodic: false,
            };
            let mut pes = Self { ..*self };
            let beta = ratio * crossover(&mut pes, &system)?.lam_c.exp();
            let mut orbit = None;
            let rate = found_or_on_the_surface(
                &mut pes,
                &system,
                beta,
                ColdOptions::default(),
                Default::default(),
                Missed::Searched,
                |coeff, k_count, map| {
                    orbit = Some((coeff.to_vec(), k_count, map));
                    Ok(())
                },
            )?;
            let (coeff, k_count, map) = orbit.expect("the orbit of a rate");
            let hessians = rate.at_nodes.0.as_deref();
            let mut look = |enough| {
                let mut counted = CountedPes {
                    inner: &mut pes,
                    counter: CallCounter::default(),
                };
                let shift = soft_bend_shift(
                    &mut counted,
                    &system,
                    beta,
                    &coeff,
                    k_count,
                    map,
                    hessians,
                    enough,
                )?;
                Ok::<_, SiError>((shift, counted.counter.gradient))
            };
            let (exact, all) = look(0.0)?;
            let (rough, few) = look(10.0)?;
            Ok((rate.log_kappa, exact, rough, [all, few]))
        }
    }

    impl Pes for Row {
        fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let all: Vec<_> = (xs.chunks_exact(n_dof))
                .map(|x| {
                    let mut at = self.at(x, &[0.0; 9]);
                    add_noise(x, &mut at.1, self.noise, self.seed);
                    for (atom, share) in [0.5, -1.0, 0.5].into_iter().enumerate() {
                        at.1[3 * atom] += share * self.push;
                    }
                    let aside = MolecularLine::through(x).map_or(0.0, |line| line.off_axis);
                    if self.lost_on_a_line && aside < 1e-12 {
                        at.1.fill(f64::NAN);
                    }
                    at
                })
                .collect();
            PesDeriv {
                energy: all.iter().map(|at| at.0).collect(),
                gradient: (deriv > 0).then(|| all.into_iter().flat_map(|at| at.1).collect()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(self.at(x, v).2)
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// The rates and the shifts are those of a ring of beads of another program.
    /// It has 64 and 96 beads, the rates are extrapolated from both, and the
    /// shifts have the action along the bend in the same form.
    #[test]
    fn an_orbit_of_another_shape_than_its_saddle_has_a_rate() -> Result<(), SiError> {
        for (surface, ratio, log_kappa, shift) in [
            (Row::BENDS, 2.0, 19.6511, -0.294),
            (Row::STRAIGHTENS, 1.5, 8.3466, -0.102),
        ] {
            assert!(surface.rate(ratio, ColdRotors::Same).is_err(), "{ratio}");
            let (rate, moved) = surface.rate(ratio, ColdRotors::Any)?;
            assert_eq!(rate.index_one_count, 1, "{ratio}");
            let found = rate.log_kappa;
            assert!((found - log_kappa).abs() < 1e-3, "{ratio}: {found}");
            let moved = moved.expect("another shape");
            assert!((moved - shift).abs() < 0.02, "{ratio}: {moved}");
        }
        Ok(())
    }

    /// The search for the orbit with its own rotations knows the noise that the one
    /// before it has found.
    #[test]
    fn noise_leaves_an_orbit_of_another_shape_its_rate() -> Result<(), SiError> {
        for ratio in [1.3, 1.5, 1.8] {
            let clean = Row::STRAIGHTENS.rate(ratio, ColdRotors::Any)?.0;
            for noise in [1.0e-7, 1.0e-6] {
                let noisy = Row {
                    noise,
                    ..Row::STRAIGHTENS
                };
                let rate = noisy.rate(ratio, ColdRotors::Any)?.0;
                let error = (rate.log_kappa - clean.log_kappa).abs();
                let bar = rate.bar;
                assert!(error <= bar, "{ratio}, {noise:e}: {error:.1e} {bar:.1e}");
            }
        }
        Ok(())
    }

    /// Noise moves the atoms of both orbits here as far off the line as a bend does. The
    /// first orbit is straight and has two rotations. The second one is bent in truth
    /// and has three.
    ///
    /// The bar holds four root mean squares of eight draws, and a Student variable is
    /// above that once in 250 rates. So a miss among the 48 draws of an orbit is no
    /// fault. More than two come by chance once in 1000 such sets, and one of twice the
    /// bar once in 20 000 rates. A bar without the noise of the products, or without that
    /// of the orbit, is refused here.
    #[test]
    fn noise_hides_no_shape_of_an_orbit_about_to_bend() -> Result<(), SiError> {
        const DRAWS: u32 = 6;
        const MISSES: usize = 2;
        for (ratio, straight, least) in [(1.044, true, 36), (1.036, false, 24)] {
            let clean = Row::STRAIGHTENS.rate(ratio, ColdRotors::Any)?.0.log_kappa;
            let (mut rates, mut missed) = (0, Vec::new());
            for (seed, step) in (1..=DRAWS).flat_map(|seed| (5..13).map(move |at| (seed, at))) {
                let noise = 2.0e-7 * f64::from(step);
                let noisy = Row {
                    noise,
                    seed,
                    ..Row::STRAIGHTENS
                };
                let Ok((rate, shift)) = noisy.rate_and_shift(ratio, ColdRotors::Any) else {
                    continue;
                };
                let (found, bar) = (rate.log_kappa, rate.bar);
                let row = format!("{ratio}, {noise:e}, draw {seed}: {found} ± {bar}, {clean}");
                assert_eq!(rate.linear, Some(straight), "{row}");
                // Only the straight orbit has another shape than the saddle.
                assert_eq!(matches!(shift, Ok(None)), !straight, "{row}");
                let error = (found - clean).abs();
                assert!(error <= 2.0 * bar, "{row}");
                if !(error <= bar) {
                    missed.push(row);
                }
                rates += 1;
            }
            assert!(rates >= least, "{ratio}: {rates} rates");
            assert!(
                missed.len() <= MISSES,
                "{rates} rates, outside: {missed:#?}"
            );
        }
        Ok(())
    }

    /// Noise bends the orbit by more than a linear molecule may be bent. The rate
    /// keeps the two rotations of the straight one, and nothing moves it.
    #[test]
    fn noise_does_not_give_a_straight_orbit_another_shape() -> Result<(), SiError> {
        let (quiet, _) = Row::BENDS.rate(1.2, ColdRotors::Any)?;
        let noisy = Row {
            noise: 1.0e-6,
            ..Row::BENDS
        };
        let (rate, moved) = noisy.rate(1.2, ColdRotors::Any)?;
        assert_eq!(moved, None);
        let apart = (rate.log_kappa - quiet.log_kappa).abs();
        assert!(apart <= rate.bar, "{apart:e} {:e}", rate.bar);
        Ok(())
    }

    /// Much noise bends this straight orbit by a third of the bend of its saddle. It still has
    /// two rotations.
    ///
    /// The bar holds the rate without noise in most draws and not in each. Of 200 draws with
    /// the largest noise here, 9 were outside, by at most 1.9 bars. The last bits of the path
    /// decide the draw, so each machine has its own.
    #[test]
    fn a_large_bend_by_noise_makes_no_orbit_bent() -> Result<(), SiError> {
        let clean = Row::STRAIGHTENS.rate(1.0487, ColdRotors::Any)?.0.log_kappa;
        let (mut rates, mut outside) = (0, Vec::new());
        for noise in (24..48).map(|at| 6.25e-7 * f64::from(at)) {
            let noisy = Row {
                noise,
                ..Row::STRAIGHTENS
            };
            let Ok((rate, _)) = noisy.rate_and_shift(1.0487, ColdRotors::Any) else {
                continue;
            };
            let (found, bar) = (rate.log_kappa, rate.bar);
            let row = format!("{noise:e}: {found} ± {bar}, {clean} without noise");
            assert_eq!(rate.linear, Some(true), "{row}");
            let apart = (found - clean).abs();
            assert!(apart <= 3.0 * bar, "{row}");
            if apart > bar {
                outside.push(row);
            }
            rates += 1;
        }
        assert!(rates >= 20, "{rates} rates");
        assert!(outside.len() <= 2, "of {rates} rates: {outside:?}");
        Ok(())
    }

    /// Noise can be all of the bend of this orbit. Beside a bent saddle that does not make
    /// it straight.
    #[test]
    fn an_orbit_within_the_noise_can_be_bent() -> Result<(), SiError> {
        let slightly = |noise| Row {
            first: -1.0e-4,
            second: -0.01,
            noise,
            push: 0.0,
            lost_on_a_line: false,
            seed: 1,
        };
        let clean = slightly(0.0).rate(1.6, ColdRotors::Any)?.0.log_kappa;
        let mut rates = 0;
        for noise in (32..104).step_by(3).map(|at| 9.375e-8 * f64::from(at)) {
            match slightly(noise).rate(1.6, ColdRotors::Any) {
                Ok((rate, _)) => {
                    assert!(
                        (rate.log_kappa - clean).abs() <= rate.bar,
                        "{noise:e}: {} ± {}, {clean} without noise",
                        rate.log_kappa,
                        rate.bar
                    );
                    rates += 1;
                }
                Err(error) => {
                    let error = error.to_string();
                    assert!(error.contains("leaves open how far"), "{noise:e}: {error}");
                }
            }
        }
        // About three of four draws have a rate.
        assert!(rates >= 10, "{rates} of 24 have a rate");
        Ok(())
    }

    /// The error of the forces moves the atoms of a straight orbit off its line. The
    /// saddle is straight too, so no bend moves the rate. A bend that the noise cannot
    /// make still does.
    #[test]
    fn noise_gives_an_orbit_no_other_shape() -> Result<(), SiError> {
        let masses = [12.0, 1.0, 12.0].map(|mass| [1822.89 * mass; 3]).concat();
        let x_ts = Row::BENDS.saddle();
        let system = ColdSystem {
            masses: &masses,
            x_ts: &x_ts,
            e_ts: Row::BENDS.at(&x_ts, &[0.0; 9]).0,
            molecule: true,
            periodic: false,
        };
        let beta = 1.2 * crossover(&mut Row::BENDS, &system)?.lam_c.exp();
        let mut found = None;
        found_or_on_the_surface(
            &mut Row::BENDS,
            &system,
            beta,
            ColdOptions::default(),
            Default::default(),
            Missed::Searched,
            |coeff, k_count, map| {
                found = Some((coeff.to_vec(), k_count, map));
                Ok(())
            },
        )?;
        let (straight, k_count, map) = found.expect("the orbit of a rate");
        let shift = |noise: f64, off: f64, linear| {
            let mut coeff = straight.clone();
            // The middle atom goes to and fro across the line, on the way between the ends.
            coeff[2 * masses.len() + 4] += off;
            let mut pes = Row {
                noise,
                ..Row::BENDS
            };
            let can = may_have_another_shape(&pes, &system, beta, &coeff, k_count, map, linear);
            assert_eq!(can.expect("shape"), off > 0.0);
            straightening_shift(&mut pes, &system, beta, &coeff, k_count, map, linear)
        };
        assert_eq!(shift(0.0, 0.0, None)?, None);
        assert_eq!(shift(1.0e-6, 1.0e-4, None)?, None);
        assert!(!matches!(shift(0.0, 1.0e-3, None), Ok(None)));
        assert!(!matches!(shift(1.0e-6, 0.1, Some(false)), Ok(None)));
        Ok(())
    }

    #[test]
    fn an_orbit_as_straight_as_its_saddle_keeps_its_rate() -> Result<(), SiError> {
        let [same, any] = [ColdRotors::Same, ColdRotors::Any]
            .map(|rotors| Row::BENDS.rate(1.2, rotors).expect("a straight orbit"));
        assert_eq!(same.0.log_kappa.to_bits(), any.0.log_kappa.to_bits());
        assert_eq!((same.0.forces, same.0.hvps), (any.0.forces, any.0.hvps));
        assert_eq!((same.1, any.1), (None, None));
        Ok(())
    }

    /// An error that is the same at every geometry bends a straight orbit, and a longer
    /// average does not see it. On the line of the orbit it is all that acts across.
    #[test]
    fn a_constant_error_does_not_bend_a_straight_orbit() -> Result<(), SiError> {
        for (surface, ratio) in [
            (Row::BENDS, 1.2),
            (Row::BENDS, 1.7),
            (Row::STRAIGHTENS, 1.5),
        ] {
            let clean = surface.rate(ratio, ColdRotors::Any)?.0;
            for push in [1.0e-7, 1.0e-6, 1.0e-5] {
                let rate = Row { push, ..surface }.rate(ratio, ColdRotors::Any)?.0;
                let apart = (rate.log_kappa - clean.log_kappa).abs();
                assert_eq!(rate.linear, Some(true), "{ratio} {push:e}");
                assert!(apart <= clean.bar, "{ratio} {push:e}: {apart:e}");
            }
        }
        Ok(())
    }

    /// The line of the orbit is asked for the error that acts across it. Forces that are
    /// not finite there do not say that there is none.
    #[test]
    fn a_line_without_finite_forces_does_not_hide_an_error() {
        for push in [1.0e-6, 1.0e-5] {
            let lost_on_a_line = true;
            let lost = Row {
                push,
                lost_on_a_line,
                ..Row::STRAIGHTENS
            };
            let found = lost.rate(1.5, ColdRotors::Any);
            let found = found.map(|(rate, _)| (rate.linear, rate.log_kappa, rate.bar));
            assert!(
                matches!(found, Err(SiError::NonFinite { .. })),
                "{push:e}: {found:?}"
            );
        }
    }

    /// This orbit is bent in truth, and the error moves its bend.
    #[test]
    fn a_constant_error_does_not_straighten_a_bent_orbit() -> Result<(), SiError> {
        for ratio in [1.9, 3.0] {
            let clean = Row::BENDS.rate(ratio, ColdRotors::Any)?.0.log_kappa;
            for push in [1.0e-6, 1.0e-5, 1.0e-4] {
                let pushed = Row { push, ..Row::BENDS };
                let rate = pushed.rate(ratio, ColdRotors::Any)?.0;
                assert_eq!(rate.linear, Some(false), "{ratio} {push:e}");
                let apart = (rate.log_kappa - clean).abs();
                assert!(
                    apart <= rate.bar,
                    "{ratio} {push:e}: {apart:e} {:e}",
                    rate.bar
                );
            }
        }
        Ok(())
    }

    /// The harmonic rate of the straight orbit goes to infinity where it bends. With its
    /// shift it lies on the curve through the rates on both sides, far from there.
    #[test]
    fn a_straight_orbit_beside_a_straight_saddle_loses_the_excess_of_its_bend(
    ) -> Result<(), SiError> {
        let (cold, moved) = Row::BENDS.rate(2.0, ColdRotors::Any)?;
        let bent = cold.log_kappa + moved.expect("another shape");
        let mut straight = Vec::new();
        for ratio in [1.4, 1.5, 1.65] {
            let (harmonic, shift, rough, calls) = Row::BENDS.soft_bend(ratio)?;
            let (shift, rough) = (shift.expect("a soft bend"), rough.expect("a soft bend"));
            // A shift that cannot matter needs only a look at the forces.
            assert!(
                (rough / shift - 1.0).abs() < 0.05,
                "{ratio}: {rough} {shift}"
            );
            assert!(3 * calls[1] < calls[0], "{ratio}: {calls:?}");
            straight.push((harmonic, shift));
        }
        let [far, near, next] = [0, 1, 2].map(|at: usize| straight[at].0 + straight[at].1);
        let (first, second) = ((near - far) / 0.1, (bent - near) / 0.5);
        let curve = far + 0.25 * first + 0.25 * 0.15 * (second - first) / 0.6;
        let shift = straight[2].1;
        assert!(shift < -1.0, "{shift}");
        assert!(
            (next - curve).abs() < 0.5 * shift.abs(),
            "{next} {curve} {shift}"
        );
        Ok(())
    }

    #[test]
    fn a_stiff_bend_makes_no_call() -> Result<(), SiError> {
        let stiff = Row {
            first: 0.3,
            second: 0.0,
            noise: 0.0,
            push: 0.0,
            lost_on_a_line: false,
            seed: 1,
        };
        let (_, shift, _, calls) = stiff.soft_bend(1.2)?;
        assert_eq!((shift, calls), (None, [0, 0]));
        Ok(())
    }

    /// Forces with an error, whose orbit is bent where the saddle is straight or
    /// the other way round.
    #[test]
    fn a_noisy_orbit_of_another_shape_has_the_rate_without_noise() -> Result<(), SiError> {
        for (surface, ratio, noise) in [
            (Row::BENDS, 1.8, 1.0e-6),
            (Row::BENDS, 2.4, 3.0e-7),
            (Row::STRAIGHTENS, 1.5, 3.0e-7),
            (Row::STRAIGHTENS, 1.5, 2.0e-6),
        ] {
            let (quiet, shift) = surface.rate(ratio, ColdRotors::Any)?;
            let (noisy, moved) = Row { noise, ..surface }.rate(ratio, ColdRotors::Any)?;
            let apart = (noisy.log_kappa - quiet.log_kappa).abs();
            assert!(
                apart <= noisy.bar + quiet.bar,
                "{ratio} {noise:e}: {apart:e} beside {:e}",
                noisy.bar
            );
            assert_eq!(noisy.index_one_count, 1, "{ratio} {noise:e}");
            assert!(quiet.force_noise.is_none());
            assert!(noisy.force_noise.is_some(), "{ratio} {noise:e}");
            let (shift, moved) = (shift.expect("another shape"), moved.expect("another shape"));
            assert!((moved - shift).abs() < 1e-3, "{ratio} {noise:e}: {moved}");
        }
        Ok(())
    }
}
