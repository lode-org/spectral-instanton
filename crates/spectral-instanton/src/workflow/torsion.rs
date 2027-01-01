//! How wrong the harmonic rate of one orbit is along the mode that takes the orbit
//! to its mirror image.
//!
//! Where a twisted orbit becomes planar, the two mirror images merge into one, and
//! the number of orbits for each saddle halves. The mode that takes one to the
//! other has no curvature there. The harmonic rate of either side diverges, and
//! around that point it counts too much of what the images share. Here the action
//! along this mode is a quartic, `B (a² − 1)²` between two images at `a = ±1`, or
//! `s a²/2 + c a⁴` about an orbit that is its own image. The integral of either
//! over its harmonic value takes one number.
//!
//! The other modes do not follow this one, so the result is an error and no
//! correction. The integral over an internal rotation is the right number.

use std::f64::consts::PI;

use super::symmetry::Path;
use super::Geometry;
use crate::step_error::{EvenModes, Orbit};
use crate::{linalg, ColdSystem, Pes, SiError};

/// Places of the orbit with a Hessian.
const PLACES: usize = 16;
/// Errors below this are not reported: what the estimate leaves out is as large.
const LEAST: f64 = 0.1;
/// Largest distance in bohr of an atom from the image of another one.
const SAME: f64 = 1.0e-2;
/// How far the atoms move along the mode for the quartic term, in bohr, and the
/// harmonic action at which they stop before that.
const REACH: f64 = 0.3;
const HARMONIC_ACTION: f64 = 2.0;
/// Barrier between the images, in units of `ħ`, above which they are separate. It
/// is taken from the softest vibration of the saddle, which costs no call.
const SEPARATE: f64 = 10.0;
/// Action at which an integrand counts as zero.
const FALL: f64 = 40.0;
/// Intervals of the trapezoidal rule. It converges exponentially here.
const INTERVALS: i32 = 400;

/// `ln` of the harmonic value over the integral of `exp(−action)` along the mode.
/// `action` is even and `reach` is where it exceeds [`FALL`].
fn excess(action: impl Fn(f64) -> f64, reach: f64, harmonic: f64) -> f64 {
    let step = reach / f64::from(INTERVALS);
    let sum: f64 = (-INTERVALS..=INTERVALS)
        .map(|i| rgsafemath_core::exp_certified(-action(step * f64::from(i))))
        .sum();
    harmonic - rgsafemath_core::ln_certified(step * sum)
}

/// Two images with the barrier `barrier` between them, each harmonic.
fn between_images(barrier: f64) -> f64 {
    // Each image has the curvature `8 B` and half of the integral.
    let harmonic = 0.5 * rgsafemath_core::ln_certified(2.0 * PI / (8.0 * barrier))
        + rgsafemath_core::ln_certified(2.0_f64);
    let reach = 1.0 + rgsafemath_core::pow_certified(FALL / barrier, 0.25);
    excess(|a| barrier * (a * a - 1.0).powi(2), reach, harmonic)
}

/// One orbit with the action `a²/2 + quartic a⁴`.
fn about_one_orbit(quartic: f64) -> f64 {
    if quartic <= 0.0 {
        // The action falls off again, towards another orbit. This is the first order.
        return 3.0 * quartic;
    }
    let reach = (2.0 * FALL)
        .sqrt()
        .min(rgsafemath_core::pow_certified(FALL / quartic, 0.25));
    let harmonic = 0.5 * rgsafemath_core::ln_certified(2.0 * PI);
    excess(|a| 0.5 * a * a + quartic * a.powi(4), reach, harmonic)
}

/// The rotation, row-major, that lays `from` on `to` best. Both are about their
/// common centres.
fn best_rotation(from: &[f64], to: &[f64], masses: &[f64]) -> Result<[f64; 9], SiError> {
    let mut s = [[0.0; 3]; 3];
    for ((a, b), mass) in
        (from.chunks_exact(3).zip(to.chunks_exact(3))).zip(masses.iter().step_by(3).cycle())
    {
        for (row, a) in s.iter_mut().zip(a) {
            for (sum, b) in row.iter_mut().zip(b) {
                *sum += mass * a * b;
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = s;
    #[rustfmt::skip]
    let form = [
        xx + yy + zz, yz - zy,      zx - xz,      xy - yx,
        yz - zy,      xx - yy - zz, xy + yx,      zx + xz,
        zx - xz,      xy + yx,      yy - xx - zz, yz + zy,
        xy - yx,      zx + xz,      yz + zy,      zz - xx - yy,
    ];
    let (_, vectors) = linalg::eigh(&form, 4)?;
    let [w, x, y, z] = [0, 1, 2, 3].map(|row| vectors[4 * row + 3]);
    Ok([
        w * w + x * x - y * y - z * z,
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        w * w - x * x + y * y - z * z,
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        w * w - x * x - y * y + z * z,
    ])
}

/// A reflection of the path with an exchange of atoms.
struct Reflection {
    atoms: Vec<usize>,
    rotation: [f64; 9],
}

impl Reflection {
    /// `x` has places with all atoms, about the centre of mass.
    fn of(&self, x: &[f64]) -> Vec<f64> {
        let r = &self.rotation;
        let mut out = Vec::with_capacity(x.len());
        for place in x.chunks_exact(3 * self.atoms.len()) {
            for atom in &self.atoms {
                let at = &place[3 * atom..3 * atom + 3];
                out.extend((0..3).map(|i| -(0..3).map(|j| r[3 * i + j] * at[j]).sum::<f64>()));
            }
        }
        out
    }
}

/// The orbit about its centre of mass at the angles of [`EvenModes`].
struct Course<'m> {
    x: Vec<f64>,
    masses: &'m [f64],
}

impl<'m> Course<'m> {
    fn new(orbit: &Orbit, masses: &'m [f64]) -> Result<Self, SiError> {
        let mut x = Vec::new();
        for theta in EvenModes::angles(orbit, masses.len()) {
            x.extend(orbit.at(theta)?);
        }
        let (mut centre, mut total) = ([0.0; 3], 0.0);
        for (i, (x, mass)) in x.iter().zip(masses.iter().cycle()).enumerate() {
            centre[i % 3] += mass * x;
            total += mass / 3.0;
        }
        for (i, x) in x.iter_mut().enumerate() {
            *x -= centre[i % 3] / total;
        }
        Ok(Self { x, masses })
    }

    /// The image with this exchange of atoms, turned to lie on the orbit.
    fn reflection(&self, atoms: Vec<usize>) -> Result<Reflection, SiError> {
        #[rustfmt::skip]
        let unturned = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut reflection = Reflection {
            atoms,
            rotation: unturned,
        };
        reflection.rotation = best_rotation(&reflection.of(&self.x), &self.x, self.masses)?;
        Ok(reflection)
    }

    /// Mean over the period of the squared mass-weighted length.
    fn mean_square(&self, shift: &[f64]) -> f64 {
        let sum: f64 = (shift.iter().zip(self.masses.iter().cycle()))
            .map(|(x, mass)| mass * x * x)
            .sum();
        sum * self.masses.len() as f64 / shift.len() as f64
    }
}

fn largest_shift(shift: &[f64]) -> f64 {
    (shift.chunks_exact(3))
        .map(|x| x.iter().map(|x| x * x).sum::<f64>().sqrt())
        .fold(0.0, f64::max)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Mass-weighted Hessians at `places`, one after the other.
fn hessians<P: Pes>(pes: &mut P, places: &[f64], roots: &[f64]) -> Result<Vec<Vec<f64>>, SiError> {
    let d = roots.len();
    let count = places.len() / d;
    let mut directions = vec![0.0; d * places.len()];
    for (axis, rows) in directions.chunks_exact_mut(places.len()).enumerate() {
        rows.iter_mut().skip(axis).step_by(d).for_each(|v| *v = 1.0);
    }
    let products = pes.products(places, &directions, count, d, d)?;
    Ok((0..count)
        .map(|place| {
            let entry = |a: usize, b: usize| products[a * places.len() + place * d + b];
            (0..d * d)
                .map(|e| (e / d, e % d))
                .map(|(a, b)| entry(a, b).midpoint(entry(b, a)) / (roots[a] * roots[b]))
                .collect()
        })
        .collect())
}

fn energies<P: Pes>(pes: &mut P, places: &[f64], d: usize) -> Result<Vec<f64>, SiError> {
    let energy = pes.try_evaluate(places, places.len() / d, d, 0)?.energy;
    if energy.len() == places.len() / d && energy.iter().all(|value| value.is_finite()) {
        Ok(energy)
    } else {
        Err(SiError::runtime(
            "the surface returned no finite energy along the soft mode",
        ))
    }
}

/// By how much `ln κ` of `orbit` is too large because the mode to its mirror image
/// is taken as harmonic. `None` where nothing of that kind applies: the images are
/// separate, neither the saddle nor the orbit is twisted or planar, or the error is
/// too small to be told. `softest` is the lowest curvature of a vibration of the
/// saddle, which is `twisted` when it differs from its mirror image.
pub(super) fn excess_of<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    geometry: &Geometry,
    orbit: &Orbit,
    (softest, twisted): (f64, bool),
) -> Result<Option<f64>, SiError> {
    let d = system.masses.len();
    let atoms = d / 3;
    let roots: Vec<f64> = system.masses.iter().map(|mass| mass.sqrt()).collect();
    let mapped: Vec<f64> = (0..PLACES)
        .map(|i| PI * (i as f64 + 0.5) / PLACES as f64)
        .collect();
    let places: Vec<f64> = mapped
        .iter()
        .flat_map(|phi| orbit.at_mapped(*phi))
        .collect();
    let path = Path::new(geometry, &places);
    if atoms < 4 || path.is_line() {
        return Ok(None);
    }

    // The closest image of the path, and all reflections that keep it.
    let course = Course::new(orbit, system.masses)?;
    let mut kept = Vec::new();
    let mut closest: Option<(f64, Vec<f64>)> = None;
    for image in path.images() {
        let reflection = course.reflection(image)?;
        let mirrored = reflection.of(&course.x);
        let half: Vec<f64> = (course.x.iter().zip(&mirrored))
            .map(|(x, y)| 0.5 * (x - y))
            .collect();
        if 2.0 * largest_shift(&half) <= SAME {
            kept.push(reflection);
            continue;
        }
        let square = course.mean_square(&half);
        if closest.as_ref().is_none_or(|(least, _)| square < *least) {
            closest = Some((square, half));
        }
    }
    if kept.is_empty() {
        let Some((square, half)) = closest else {
            return Ok(None);
        };
        if beta * softest * square / 8.0 > SEPARATE {
            return Ok(None);
        }
        let hessians = hessians(pes, &places, &roots)?;
        let modes = EvenModes::of(system, beta, orbit, &hessians)?;
        return Ok(from_the_image(&modes, &half, &roots, beta));
    }
    if !twisted && !path.is_planar() {
        return Ok(None);
    }
    let hessians = hessians(pes, &places, &roots)?;
    let modes = EvenModes::of(system, beta, orbit, &hessians)?;
    let angles = EvenModes::angles(orbit, d);
    let odd = modes.modes.iter().find(|(_, mode)| {
        let u: Vec<f64> = (angles.iter())
            .flat_map(|theta| modes.displacement(mode, *theta))
            .collect();
        (kept.iter()).all(|reflection| dot(&u, &reflection.of(&u)) < -0.5 * dot(&u, &u))
    });
    let Some((curvature, mode)) = odd.filter(|(curvature, _)| *curvature > 0.0) else {
        return Ok(None);
    };
    let shifts: Vec<Vec<f64>> = (mapped.iter())
        .map(|phi| Ok(modes.displacement(mode, orbit.map.inverse(*phi)?.theta)))
        .collect::<Result<_, SiError>>()?;
    let cartesian: Vec<f64> = (shifts.iter())
        .flat_map(|u| u.iter().zip(&roots).map(|(u, root)| u / root))
        .collect();
    let stiffness = beta * curvature;
    let size = (REACH / largest_shift(&cartesian)).min((2.0 * HARMONIC_ACTION / stiffness).sqrt());
    let moved: Vec<f64> = (places.iter().zip(&cartesian))
        .map(|(x, u)| x + size * u)
        .collect();
    let energy = energies(pes, &[places.as_slice(), &moved].concat(), d)?;
    let (rest, displaced) = energy.split_at(PLACES);
    let quartic: f64 = (0..PLACES)
        .zip(modes.weights(PLACES))
        .map(|(i, weight)| {
            let bent: f64 = (hessians[i].chunks_exact(d).zip(&shifts[i]))
                .map(|(row, u)| u * dot(row, &shifts[i]))
                .sum();
            weight * beta * (displaced[i] - rest[i] - 0.5 * size * size * bent)
        })
        .sum();
    Ok(told(about_one_orbit(
        quartic / (stiffness * size * size).powi(2),
    )))
}

fn told(excess: f64) -> Option<f64> {
    (excess.abs() > LEAST).then_some(excess)
}

/// `half` is half the way from the image to the orbit. Every mode takes its share
/// of it, and the soft ones decide.
fn from_the_image(modes: &EvenModes, half: &[f64], roots: &[f64], beta: f64) -> Option<f64> {
    let weighted: Vec<f64> = half
        .iter()
        .zip(roots.iter().cycle())
        .map(|(x, m)| x * m)
        .collect();
    let waves = modes.waves_of(&weighted);
    let compliance: f64 = (modes.modes.iter())
        .filter(|(curvature, _)| *curvature > 0.0)
        .map(|(curvature, mode)| dot(mode, &waves).powi(2) / curvature)
        .sum();
    let square: f64 = (modes.modes.iter())
        .map(|(_, mode)| dot(mode, &waves).powi(2))
        .sum();
    let barrier = beta * square * square / (8.0 * compliance);
    (barrier > 0.0 && barrier.is_finite())
        .then(|| between_images(barrier))
        .and_then(told)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// From mpmath, 20 digits.
    #[test]
    fn the_integrals_over_the_quartics_are_right() {
        for (quartic, value) in [
            (0.01, 0.026_294_071_990_560_89),
            (0.2, 0.229_998_250_130_459_97),
            (3.0, 0.690_924_968_417_954_3),
        ] {
            assert!((about_one_orbit(quartic) - value).abs() < 1.0e-12);
        }
        for (barrier, value) in [
            (0.1, 0.408_635_884_884_688_04),
            (1.0, -0.107_561_299_969_086_45),
            (20.0, -0.009_901_675_086_999_543),
        ] {
            assert!((between_images(barrier) - value).abs() < 1.0e-12);
        }
    }

    #[test]
    fn the_image_of_a_turned_molecule_is_laid_back() {
        let masses = [1.0, 12.0, 16.0, 19.0].map(|m| [m; 3]).concat();
        let x = [1.5, 0.0, -0.4, 0.0, 0.1, 0.0, 0.0, 0.0, 2.4, 0.6, 1.6, 3.0];
        let mut centred = x.to_vec();
        for k in 0..3 {
            let centre: f64 = (0..4).map(|a| masses[3 * a] * x[3 * a + k]).sum::<f64>() / 48.0;
            (0..4).for_each(|a| centred[3 * a + k] -= centre);
        }
        let (s, c) = 0.7_f64.sin_cos();
        let turned: Vec<f64> = (centred.chunks_exact(3))
            .flat_map(|x| [c * x[0] - s * x[2], x[1], s * x[0] + c * x[2]])
            .collect();
        let r = best_rotation(&turned, &centred, &masses).unwrap();
        for (from, to) in turned.chunks_exact(3).zip(centred.chunks_exact(3)) {
            for i in 0..3 {
                assert!((dot(&r[3 * i..3 * i + 3], from) - to[i]).abs() < 1.0e-12);
            }
        }
    }
}
