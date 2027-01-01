//! What Hessian-vector products that are not the derivatives of the forces do to `ln κ`.
//!
//! The orbit comes from the forces and the determinant from the products of the engine. No grid
//! and no second product shows an error of the products, because it is the same every time. The
//! forces show it: `E v = P v − (∇V(x + h v) − ∇V(x − h v)) / 2h` is zero for a right product
//! `P v`. At first order
//!
//! `δ ln κ = tr(G_‡ E_‡) − Σ_i tr(G_i E_i)`
//!
//! with the response `G` of the vibrations of the saddle `‡` and of the fluctuations at the
//! places `i` of the orbit.
//!
//! `E` in all modes of `G` costs too much for a row whose products are right. A look comes first:
//! `uᵀE u` with `u = Σ_m ± √|g_m| v_m` over the modes of one `G`, whose mean over the signs is the
//! sum over the modes without regard to the sign of `g_m`. It takes one product and four forces.
//! Where a look finds something the modes of its place are measured, and those of all other places
//! where these agree.
//!
//! The part is an estimate and goes into the bar, not into the rate.

use std::f64::consts::PI;

use crate::chirp::{kink_moments, ChirpGrid};
use crate::cold::{reflection, system_motion};
use crate::error::SiError;
use crate::linalg;
use crate::pes::unit_directions;
use crate::step_error::{product_noise, saddle_response, Measured, Orbit, Response, Row};
use crate::ColdSystem;

/// Factor on the first-order part. An engine that takes two forces at a long step has an error that
/// is not linear in the direction, and the part of its modes is not that of the determinant.
const MARGIN: f64 = 2.0;
/// Looks at each place.
const LOOKS: usize = 2;
/// Share of the target that a look has to find, beyond so many deviations of its noise.
const LOOK_SHARE: f64 = 0.03;
const LOOK_DEVIATIONS: f64 = 2.5;
/// Deviations of its noise that the part itself needs, and what it holds of them.
const DEVIATIONS: f64 = 2.5;
const NOISE_ERRORS: f64 = 2.0;
/// The same for all entries of `E` together, which can be wrong where the part is small.
const DEVIATIONS_OF_ALL: f64 = 5.0;
/// Share of the target below which the part is left out, and the smallest part.
const SMALLEST_SHARE: f64 = 0.1;
const SMALLEST_PART: f64 = 1e-6;
/// Places of the half period: the fewest, and the most that [`SHARE`] of the calls of the row pay
/// for. An orbit that is its own mirror image has twice the fewest, and the second half of them is
/// free. Along a cold path with unlike sides the part is what large terms leave of each other.
const PLACES: usize = 3;
const MOST_PLACES: usize = 6;
const SHARE: f64 = 0.07;
/// Steps of the differences in bohr, and the one without noise.
const STEPS: [f64; 4] = [5.0e-3, 1.0e-2, 2.0e-2, 4.0e-2];
const QUIET_STEP: f64 = 1.0e-2;
/// Modes of a response that are smaller than this part of the largest one are left out.
const SMALLEST_MODE: f64 = 1e-9;

/// The surface of a run: the products of its engine, and its gradients.
pub(crate) struct Answers<'a> {
    #[allow(clippy::type_complexity)]
    pub products: &'a mut dyn FnMut(&[Row]) -> Result<Vec<Vec<f64>>, SiError>,
    #[allow(clippy::type_complexity)]
    pub gradients: &'a mut dyn FnMut(&[Vec<f64>]) -> Result<Vec<Vec<f64>>, SiError>,
}

/// Estimated size of the part, with its margin. Zero where the products agree with the forces,
/// or where it is too small to count beside `target`. `noise` is the error of one component of a
/// force, where the rate measured it, and `calls` are the forces and products that the rate took.
pub(crate) fn ln_kappa_product_error(
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    noise: Option<f64>,
    target: f64,
    calls: u64,
    mut answers: Answers<'_>,
) -> Result<f64, SiError> {
    let step = noise.map_or(QUIET_STEP, step_for);
    let places = places(system, beta, orbit, calls, &mut answers)?;
    let mut middles = Vec::new();
    if noise.is_none() {
        let asked: Vec<Vec<f64>> = places.iter().map(|place| place.x.clone()).collect();
        middles = (answers.gradients)(&asked)?;
    }
    let looks: Vec<Row> = (places.iter().enumerate())
        .flat_map(|(at, place)| (0..LOOKS).map(move |look| place.look(LOOKS * at + look)))
        .collect();
    let seen = misses(&looks, step, &mut answers)?;
    // Noise below what a search for an orbit measures.
    let noise = noise.unwrap_or_else(|| {
        let left = seen.iter().enumerate().map(|(at, seen)| {
            let middle = &middles[at / LOOKS];
            (seen.around.iter().zip(middle)).map(|(around, middle)| (around + 6.0 * middle).powi(2))
        });
        let values = seen.len() * system.masses.len();
        (left.flatten().sum::<f64>() / (70.0 * values as f64)).sqrt()
    });
    let entry = noise * product_noise(4) / step;
    let mut suspects = vec![false; places.len()];
    for (at, ((_, u), seen)) in looks.iter().zip(&seen).enumerate() {
        let counts = places[at / LOOKS].counts;
        let look = counts * dot(u, &seen.miss);
        let deviation = counts.abs() * entry * dot(u, u);
        if !(look.is_finite() && deviation.is_finite()) {
            return Err(not_finite());
        }
        suspects[at / LOOKS] |= look.abs() - LOOK_DEVIATIONS * deviation > LOOK_SHARE * target;
    }
    let of = |suspect: bool| {
        (places.iter().zip(&suspects))
            .filter_map(move |(place, own)| (*own == suspect).then_some(place))
    };
    // Noise can take a look beyond its limit. The modes of that place alone show it.
    let mut all = Sums::default();
    let mut wrong = false;
    for place in of(true) {
        let here = place.measured(step, entry, &mut answers)?;
        wrong |= here.is_wrong();
        all.add(&here);
    }
    if !(wrong || all.is_wrong()) {
        return Ok(0.0);
    }
    for place in of(false) {
        all.add(&place.measured(step, entry, &mut answers)?);
    }
    let part = MARGIN * all.part.abs() + NOISE_ERRORS * all.variance.sqrt();
    let least = SMALLEST_PART.max(SMALLEST_SHARE * target);
    Ok(if all.is_wrong() && part > least {
        part
    } else {
        0.0
    })
}

/// What the modes of some places add up to.
#[derive(Default)]
struct Sums {
    /// Their part of `δ ln κ`, and its variance from the noise.
    part: f64,
    variance: f64,
    /// Squares of the entries of `E` between the modes, each in units of its variance.
    squares: f64,
    entries: usize,
}

impl Sums {
    fn add(&mut self, other: &Self) {
        self.part += other.part;
        self.variance += other.variance;
        self.squares += other.squares;
        self.entries += other.entries;
    }

    /// Whether this is more than noise.
    fn is_wrong(&self) -> bool {
        let entries = self.entries as f64;
        self.part.abs() > DEVIATIONS * self.variance.sqrt()
            || self.squares - entries > DEVIATIONS_OF_ALL * (2.0 * entries).sqrt()
    }
}

/// The error of fourth order of a difference grows as the fourth power of its step, and what
/// noise leaves falls as the step.
fn step_for(noise: f64) -> f64 {
    let best = 0.04 * rgsafemath_core::pow_certified(noise.max(1e-12) / 1e-6, 0.2);
    let far = |step: f64| rgsafemath_core::ln_certified(step / best).abs();
    (STEPS.into_iter()).fold(
        STEPS[0],
        |near, step| {
            if far(step) < far(near) {
                step
            } else {
                near
            }
        },
    )
}

fn not_finite() -> SiError {
    SiError::NonFinite {
        quantity: std::borrow::Cow::Borrowed("comparison of the products with the forces"),
    }
}

/// The saddle, or a place of the orbit.
struct Place {
    x: Vec<f64>,
    /// How often its part counts, with the sign of the saddle or of the orbit.
    counts: f64,
    modes: Vec<Mode>,
}

/// A mode of a response.
struct Mode {
    value: f64,
    /// Displacement by one mass-weighted unit, in bohr.
    unit: Vec<f64>,
}

impl Place {
    fn new(x: Vec<f64>, counts: f64, response: &[f64], masses: &[f64]) -> Result<Self, SiError> {
        let d = masses.len();
        let (values, vectors) = linalg::eigh(response, d)?;
        let largest = values.iter().fold(0.0_f64, |most, g| most.max(g.abs()));
        let modes = (values.iter().enumerate())
            .filter(|(_, value)| value.abs() > SMALLEST_MODE * largest)
            .map(|(mode, value)| Mode {
                value: *value,
                unit: (0..d)
                    .map(|a| vectors[a * d + mode] / masses[a].sqrt())
                    .collect(),
            })
            .collect();
        Ok(Self { x, counts, modes })
    }

    /// `E` between all modes, with the noise `entry` of one component of `E v` for a unit `v`.
    fn measured(&self, step: f64, entry: f64, answers: &mut Answers<'_>) -> Result<Sums, SiError> {
        let asked: Vec<Row> = (self.modes.iter())
            .map(|mode| (self.x.clone(), mode.unit.clone()))
            .collect();
        let seen = misses(&asked, step, answers)?;
        let mut sums = Sums::default();
        for (a, (mode, seen_here)) in self.modes.iter().zip(&seen).enumerate() {
            let long = dot(&mode.unit, &mode.unit);
            sums.part += self.counts * mode.value * dot(&mode.unit, &seen_here.miss);
            sums.variance += (self.counts * mode.value * entry * long).powi(2);
            for (other, seen_other) in self.modes.iter().zip(&seen).take(a + 1) {
                let miss =
                    0.5 * (dot(&other.unit, &seen_here.miss) + dot(&mode.unit, &seen_other.miss));
                let across = dot(&mode.unit, &other.unit);
                let both = long * dot(&other.unit, &other.unit) + across * across;
                sums.squares += miss * miss / (0.5 * entry * entry * both);
                sums.entries += 1;
            }
        }
        if !(sums.part.is_finite() && sums.variance.is_finite()) {
            return Err(not_finite());
        }
        Ok(sums)
    }

    /// The direction of the look `number`, whose signs are the same in every run.
    fn look(&self, number: usize) -> Row {
        let mut u = vec![0.0; self.x.len()];
        for (at, mode) in self.modes.iter().enumerate() {
            let share = mode.value.abs().sqrt() * sign(number, at);
            (u.iter_mut().zip(&mode.unit)).for_each(|(u, v)| *u += share * v);
        }
        (self.x.clone(), u)
    }
}

/// A sign that has no pattern in `look` and `mode`.
fn sign(look: usize, mode: usize) -> f64 {
    let mut bits = ((look as u64) << 32 | mode as u64).wrapping_add(1);
    bits = bits.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    if (bits ^ (bits >> 31)) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// The saddle and the places of the orbit that have to be asked, with their responses. The
/// products along the axes there give the Hessians.
fn places(
    system: &ColdSystem<'_>,
    beta: f64,
    orbit: &Orbit,
    calls: u64,
    answers: &mut Answers<'_>,
) -> Result<Vec<Place>, SiError> {
    let masses = system.masses;
    let motion = system_motion(system)?;
    let mirror = if system.molecule && !system.periodic {
        reflection::of_coordinates(masses, [&orbit.at_mapped(0.0), &orbit.at_mapped(PI)])?
    } else {
        None
    };
    let (own, count) = if mirror.is_some() {
        (PLACES, 2 * PLACES)
    } else {
        // A Hessian and the looks, at the saddle too.
        let each = masses.len() + 5 * LOOKS;
        let paid = (SHARE * calls as f64 / each as f64) as usize;
        let own = paid.saturating_sub(1).clamp(PLACES, MOST_PLACES);
        (own, own)
    };
    let mut asked = vec![system.x_ts.to_vec()];
    asked.extend((0..own).map(|i| orbit.at_mapped(PI * (i as f64 + 0.5) / count as f64)));
    let mut along = hessians(masses, &asked, answers)?;
    let saddle = saddle_response(system, beta, motion, &along.remove(0).hessian)?;
    if let Some(mirror) = &mirror {
        for i in (0..own).rev() {
            let hessian = turned(mirror, &along[i].hessian);
            along.push(Measured {
                hessian,
                error: Vec::new(),
            });
        }
    }
    let star = if orbit.map.is_plain() {
        let grid = ChirpGrid::new(orbit.map, beta, 4 * orbit.k_count.max(16))?;
        kink_moments(&orbit.coeff, orbit.k_count, masses, &grid)?.0 * 2.0 * PI / beta
    } else {
        orbit.map.theta_star
    };
    let response = Response::new(system, beta, orbit, motion, &along, Some(star))?;
    let on_orbit = -0.5 * (count / own) as f64;
    let responses = std::iter::once((1.0, saddle))
        .chain((response.green.into_iter().take(own)).map(|green| (on_orbit, green)));
    (asked.into_iter().zip(responses))
        .map(|(x, (counts, response))| Place::new(x, counts, &response, masses))
        .collect()
}

/// Mass-weighted Hessians from the products along the axes.
fn hessians(
    masses: &[f64],
    places: &[Vec<f64>],
    answers: &mut Answers<'_>,
) -> Result<Vec<Measured>, SiError> {
    let d = masses.len();
    let axes: Vec<Row> = places.iter().flat_map(|x| unit_directions(x)).collect();
    let products = (answers.products)(&axes)?;
    let at_place = |products: &[Vec<f64>]| {
        let mut hessian = vec![0.0; d * d];
        for (a, product) in products.iter().enumerate() {
            for (b, value) in product.iter().enumerate() {
                let share = 0.5 * value / (masses[a] * masses[b]).sqrt();
                hessian[a * d + b] += share;
                hessian[b * d + a] += share;
            }
        }
        Measured {
            hessian,
            error: Vec::new(),
        }
    };
    Ok(products.chunks(d).map(at_place).collect())
}

/// `R H Rᵀ` for the symmetric `H`.
fn turned(r: &[f64], h: &[f64]) -> Vec<f64> {
    let d = (h.len() as f64).sqrt().round() as usize;
    // `R A`, transposed. Twice gives `R (R H)ᵀ = R H Rᵀ`.
    let half = |a: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; d * d];
        for (i, row) in r.chunks_exact(d).enumerate() {
            for (share, from) in row.iter().zip(a.chunks_exact(d)) {
                if *share != 0.0 {
                    (0..d).for_each(|j| out[j * d + i] += share * from[j]);
                }
            }
        }
        out
    };
    half(&half(h))
}

/// The product along a direction beside the change of the gradients.
struct Seen {
    /// The product less the change of the gradient, `E v`.
    miss: Vec<f64>,
    /// `g(−2h) − 4 g(−h) − 4 g(h) + g(2h)`, which with six times the gradient between them is
    /// noise and the fourth power of the step.
    around: Vec<f64>,
}

fn misses(asked: &[Row], step: f64, answers: &mut Answers<'_>) -> Result<Vec<Seen>, SiError> {
    let products = (answers.products)(asked)?;
    let points: Vec<Vec<f64>> = (asked.iter())
        .flat_map(|(x, v)| {
            let share = step / dot(v, v).sqrt();
            [-2.0, -1.0, 1.0, 2.0]
                .map(|by| (x.iter().zip(v)).map(|(x, v)| x + by * share * v).collect())
        })
        .collect();
    let gradients = (answers.gradients)(&points)?;
    let d = asked.first().map_or(0, |(x, _)| x.len());
    let right = |rows: &[Vec<f64>], count: usize| {
        rows.len() == count && rows.iter().all(|row| row.len() == d)
    };
    if !(right(&products, asked.len()) && right(&gradients, points.len())) {
        return Err(SiError::value("a surface answered with another length"));
    }
    Ok((asked.iter().zip(&products).zip(gradients.chunks_exact(4)))
        .map(|(((_, v), product), g)| {
            let share = dot(v, v).sqrt() / step;
            let slope = |a: usize| (8.0 * (g[2][a] - g[1][a]) - (g[3][a] - g[0][a])) / 12.0;
            Seen {
                miss: (0..d).map(|a| product[a] - share * slope(a)).collect(),
                around: (0..d)
                    .map(|a| g[0][a] + g[3][a] - 4.0 * (g[1][a] + g[2][a]))
                    .collect(),
            }
        })
        .collect())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cold::found_or_on_the_surface;
    use crate::force_jump::tests::MASSES;
    use crate::orbit_hessians::Missed;
    use crate::{ColdOptions, ColdRate, Pes, PesDeriv};

    /// `V = v₀ sech² x + a x sech² x + k/2 (1 + c tanh² x) y² + k/2 z²` for one atom. The curvature
    /// along `y` in the products is off by `steady + growing · tanh² x` parts of `k`.
    #[derive(Clone, Copy)]
    struct Barrier {
        tilt: f64,
        steady: f64,
        growing: f64,
        /// Typical error of a component of a gradient in hartree/bohr.
        noise: f64,
        draw: u64,
        gradients: u64,
        products: u64,
    }

    const V0: f64 = 0.02;
    const K: f64 = 0.04;
    const C: f64 = -0.3;

    impl Barrier {
        const RIGHT: Self = Self {
            tilt: 0.0,
            steady: 0.0,
            growing: 0.0,
            noise: 0.0,
            draw: 0,
            gradients: 0,
            products: 0,
        };

        fn wrong(steady: f64, growing: f64) -> Self {
            Self {
                steady,
                growing,
                ..Self::RIGHT
            }
        }

        /// `V` along `x` alone with its first two derivatives.
        fn along(&self, x: f64) -> [f64; 3] {
            let (t, a) = (x.tanh(), self.tilt);
            let s = 1.0 - t * t;
            let height = V0 + a * x;
            [
                height * s,
                a * s - 2.0 * height * s * t,
                -4.0 * a * s * t + height * s * (4.0 * t * t - 2.0 * s),
            ]
        }
    }

    impl Pes for Barrier {
        fn evaluate(&mut self, xs: &[f64], _: usize, d: usize, deriv: u8) -> PesDeriv {
            let (mut energy, mut gradient) = (Vec::new(), Vec::new());
            for r in xs.chunks_exact(d) {
                self.gradients += 1;
                let [v, slope, _] = self.along(r[0]);
                let t = r[0].tanh();
                let k = K * (1.0 + C * t * t);
                let k_slope = K * C * 2.0 * t * (1.0 - t * t);
                energy.push(v + 0.5 * k * r[1] * r[1] + 0.5 * K * r[2] * r[2]);
                let right = [slope + 0.5 * k_slope * r[1] * r[1], k * r[1], K * r[2]];
                for (axis, right) in right.into_iter().enumerate() {
                    gradient.push(right + self.noise * normal(r, self.draw + axis as u64));
                }
            }
            PesDeriv {
                energy,
                gradient: (deriv > 0).then_some(gradient),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            self.products += 1;
            let [_, _, curvature] = self.along(x[0]);
            let t = x[0].tanh();
            let s = 1.0 - t * t;
            let k = K * (1.0 + C * t * t + self.steady + self.growing * t * t);
            let across = K * C * 2.0 * t * s * x[1];
            let bent = K * C * s * (s - 2.0 * t * t) * x[1] * x[1];
            Ok(vec![
                (curvature + bent) * v[0] + across * v[1],
                across * v[0] + k * v[1],
                K * v[2],
            ])
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    /// A normal number that depends on every bit of the place.
    fn normal(x: &[f64], draw: u64) -> f64 {
        let mut state = x.iter().fold(draw.wrapping_mul(977) + 1, |state, x| {
            (state ^ x.to_bits())
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left(29)
        });
        let mut uniform = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut bits = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((bits ^ (bits >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        (-2.0 * (1.0 - uniform()).ln()).sqrt() * (2.0 * PI * uniform()).cos()
    }

    /// `β` of 26 K, half of the crossover temperature.
    const BETA: f64 = 1.0 / (crate::spectral::KB_DEFAULT * 26.0);

    fn system() -> ColdSystem<'static> {
        ColdSystem {
            masses: &MASSES,
            x_ts: &[0.0; 3],
            e_ts: V0,
            molecule: false,
            periodic: false,
        }
    }

    fn rate(barrier: &Barrier) -> Result<(ColdRate, Orbit), SiError> {
        let mut orbit = None;
        let rate = found_or_on_the_surface(
            &mut barrier.clone(),
            &system(),
            BETA,
            ColdOptions::default(),
            Default::default(),
            Missed::Refused,
            &mut |coeff: &[f64], k_count: usize, map| {
                orbit = Some(Orbit::new(coeff, k_count, map));
                Ok(())
            },
        )?;
        Ok((rate, orbit.expect("an orbit")))
    }

    /// The part, and the products and gradients that it took.
    fn part(barrier: &Barrier, orbit: &Orbit, target: f64) -> Result<(f64, [u64; 2]), SiError> {
        part_of(barrier, orbit, target, 0)
    }

    /// [`part`] in a row that took so many calls.
    fn part_of(
        barrier: &Barrier,
        orbit: &Orbit,
        target: f64,
        calls: u64,
    ) -> Result<(f64, [u64; 2]), SiError> {
        let pes = std::cell::RefCell::new(*barrier);
        let answers = Answers {
            products: &mut |rows| {
                let mut pes = pes.borrow_mut();
                rows.iter().map(|(x, v)| pes.product(x, v)).collect()
            },
            gradients: &mut |places| {
                let found = pes
                    .borrow_mut()
                    .evaluate(&places.concat(), places.len(), 3, 1);
                let gradient = found.gradient.expect("gradients");
                Ok(gradient.chunks_exact(3).map(<[f64]>::to_vec).collect())
            },
        };
        let noise = Some(barrier.noise).filter(|noise| *noise > 0.0);
        let part = ln_kappa_product_error(&system(), BETA, orbit, noise, target, calls, answers)?;
        let pes = pes.borrow();
        Ok((part, [pes.products, pes.gradients]))
    }

    #[test]
    fn right_products_cost_two_looks_and_have_no_part() -> Result<(), SiError> {
        for tilt in [0.0, 1.0e-3] {
            let right = Barrier {
                tilt,
                ..Barrier::RIGHT
            };
            let orbit = rate(&Barrier::RIGHT)?.1;
            for target in [1e-2, 1e-4, 1e-6] {
                // Three products for a Hessian at each of four places.
                let calls = [4 * (3 + 2), 4 * (1 + 2 * 4)];
                assert_eq!(
                    part(&right, &orbit, target)?,
                    (0.0, calls),
                    "{tilt} {target:e}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_row_with_many_calls_has_more_places() -> Result<(), SiError> {
        let orbit = rate(&Barrier::RIGHT)?.1;
        // Three products and ten for the looks, at the saddle and each other place.
        for (calls, places) in [(100, 3), (900, 3), (1_000, 4), (1_200, 5), (1_000_000, 6)] {
            let taken = [(places + 1) * 5, (places + 1) * 9];
            let found = part_of(&Barrier::RIGHT, &orbit, 1e-3, calls)?;
            assert_eq!(found, (0.0, taken), "{calls}");
        }
        Ok(())
    }

    /// What the wrong products do to the rate, which nothing else in the rate shows.
    #[test]
    fn the_part_is_what_wrong_products_do_to_the_rate() -> Result<(), SiError> {
        let (clean, orbit) = rate(&Barrier::RIGHT)?;
        for (steady, growing) in [(0.0, 0.01), (0.0, -0.01), (0.0, 1e-3), (0.01, -0.02)] {
            let wrong = Barrier::wrong(steady, growing);
            let found = rate(&wrong)?.0;
            let moved = (found.log_kappa - clean.log_kappa).abs();
            assert!(moved > found.bar + clean.bar, "{moved} {}", found.bar);
            let share = part(&wrong, &orbit, 1e-3)?.0 / MARGIN / moved;
            assert!((0.8..1.2).contains(&share), "{steady} {growing}: {share}");
        }
        Ok(())
    }

    /// The same error at the saddle takes most of it out of `ln κ`, and a look that sees it
    /// does not make it larger.
    #[test]
    fn an_error_that_is_the_same_everywhere_is_small() -> Result<(), SiError> {
        let (clean, orbit) = rate(&Barrier::RIGHT)?;
        let wrong = Barrier::wrong(0.01, 0.0);
        let moved = (rate(&wrong)?.0.log_kappa - clean.log_kappa).abs();
        let (part, [products, _]) = part(&wrong, &orbit, 1e-3)?;
        assert!(products > 4 * (3 + 2));
        assert!(
            part >= moved && part < 0.1 * 0.01 * BETA * (K / MASSES[0]).sqrt(),
            "{part} {moved}"
        );
        Ok(())
    }

    /// Noise of the forces is in the comparison and no error of the products.
    #[test]
    fn noise_makes_no_right_product_wrong() -> Result<(), SiError> {
        let orbit = rate(&Barrier::RIGHT)?.1;
        let (mut charged, mut missed) = (0, 0);
        let (mut alarms, mut whole) = (0, 0);
        for draw in 0..100 {
            for noise in [1e-7, 1e-6] {
                let noisy = |barrier| Barrier {
                    noise,
                    draw: 10 * draw,
                    ..barrier
                };
                let (right, [products, _]) = part(&noisy(Barrier::RIGHT), &orbit, 1e-3)?;
                charged += usize::from(right > 0.0);
                alarms += usize::from(products > 4 * (3 + 2));
                // Three modes at each place.
                whole += usize::from(products == 4 * (3 + 2 + 3));
                missed +=
                    usize::from(part(&noisy(Barrier::wrong(0.0, 0.03)), &orbit, 1e-3)?.0 == 0.0);
            }
        }
        assert!(charged <= 4 && missed == 0, "{charged} {missed}");
        // Two looks at each of four places, beyond 2.5 deviations.
        // The modes of one place mostly tell that it is noise.
        assert!(alarms <= 40 && whole <= 4, "{alarms} {whole}");
        Ok(())
    }

    #[test]
    fn an_answer_that_is_not_finite_is_no_part_of_zero() -> Result<(), SiError> {
        let orbit = rate(&Barrier::RIGHT)?.1;
        for noise in [0.0, 1e-7] {
            let lost = Barrier {
                noise,
                steady: f64::NAN,
                ..Barrier::RIGHT
            };
            assert!(part(&lost, &orbit, 1e-3).is_err());
        }
        Ok(())
    }
}
