//! Derivatives of the surface along a closed path, from a few times of it.
//!
//! The first-order correction needs the second, third and fourth derivatives at
//! every bead, on several numbers of beads. All of them are smooth along the
//! path. They are measured at equal steps of the mapped time, where the orbit is
//! a short cosine series, and interpolated by cosines to the beads. A finer ring
//! then costs no call.
//!
//! The fourth derivatives enter only as `V⁗ : G ⊗ G` with the propagator `G` of a
//! bead to itself. In the eigenvectors `q` of `G` this needs `V⁗(s,s,t,u)` and no
//! term with four different vectors. The products along `q_s` and `q_s + q_t`
//! give those and all third derivatives: with `F(v) = V⁗(v,v,v,·)`,
//!
//! ```text
//! P_st = [F(s+t) − F(s) − F(t)]/3 = V⁗(s,s,t,·) + V⁗(s,t,t,·),
//! V⁗(s,s,t,u) = ½ [P_st(u) + P_su(t) − P_tu(s)],   V⁗(s,s,t,t) = P_st(s) − F(s)(t).
//! ```
//!
//! The propagator of another number of beads has other eigenvectors. What is
//! then left out is of second order in their rotation, `1/N⁴` in the beads.
//!
//! A motion of the whole molecule leaves the energy as it is. Differentiating
//! `V(x + ε(s + L x)) = V(x)` gives every derivative with a leg `g = s + L x` from
//! the order below:
//!
//! ```text
//! V‴(g,b,c) = −V″(Lb,c) − V″(b,Lc),
//! V⁗(g,b,c,d) = −V‴(Lb,c,d) − V‴(b,Lc,d) − V‴(b,c,Ld).
//! ```
//!
//! The change of the Hessian along the path is the third derivatives with a leg
//! along it, and their change the fourth ones. [`PathDerivatives::coupling_only`]
//! takes no others, so it asks the surface for the Hessians alone.

use std::f64::consts::{PI, SQRT_2};

use crate::anharmonic::Generator;
use crate::bead_times::BeadTimes;
use crate::bend::{combine, dot, gram, Ring};
use crate::error::SiError;
use crate::linalg;
use crate::line::MolecularLine;
use crate::node_hessians::random_sign;
use crate::pes::Pes;
use crate::step_error::Orbit;

/// The closed path of which the derivatives are.
enum Source<'m> {
    Rest,
    Orbit(&'m Orbit),
    /// The distinct beads of an even ring, at `τ = (j + ½) β_N`.
    Ring(Vec<f64>),
}

/// Largest displacement in bohr of the shorter step for surfaces that give products
/// only. Third and fourth derivatives are then differences of products.
pub(crate) const STEP: f64 = 0.02;
/// Largest part of the width of the barrier that the shorter step goes along the path,
/// see [`PathDerivatives::width`], and of the amplitude of the fluctuations along its
/// own direction.
const OF_WIDTH: f64 = 0.15;
const OF_AMPLITUDE: f64 = 0.5;
/// Smallest part of [`STEP`]. The noise of a fourth derivative grows with the inverse
/// square of the step.
const SMALLEST: f64 = 1.0 / 32.0;
/// Smallest multiple of the displacement of the forces that a product is a difference of. Such
/// products have an error that is another one in every direction, and a shorter step shows
/// that in place of the surface.
const OF_PRODUCT: f64 = 4.0;
/// One more pair of products at every time shows their noise. With this multiple
/// of [`STEP`] between the other two, the weights below take a slope or a
/// curvature and its error of second order out of the three values.
const BETWEEN: f64 = 1.5;
const ONLY_NOISE: [f64; 3] = [1.75, -3.0, 1.25];
/// Places of the derivatives of [`PathDerivatives::along_from_hessians`] and of
/// [`PathDerivatives::redraw`].
pub(crate) const FROM_HESSIANS: usize = 2;
pub(crate) const REDRAWN: usize = 3;
/// Steps of the mapped half period on the first and on the finest grid. A smooth
/// surface takes 16 to 64. Where a fitted surface joins two forms its fourth
/// derivative has a peak as narrow as [`STEP`], which takes hundreds.
const FEWEST: usize = 8;
const MOST: usize = 1024;
/// The same for [`PathDerivatives::coupling_only`]. A second derivative along the
/// path is not known better with more times where the Hessians have noise.
const MOST_OF_COUPLING: usize = 256;

/// A bent molecule whose atoms all come this close to one line, in bohr, has no turn
/// about that line there. The basis across the rigid motions then jumps from one time
/// to the next, and the interpolated derivatives have no meaning.
const ALMOST_STRAIGHT: f64 = 1.0e-4;

/// The vectors along which one time takes its derivatives, and the shorter step in bohr
/// along each.
struct Wanted {
    time: usize,
    along: Vec<Vec<f64>>,
    steps: Vec<f64>,
}

/// Third derivatives and `V⁗(s,s,t,u)` at one time.
#[derive(Clone)]
struct Orders {
    third: Vec<f64>,
    /// `m³` values in the basis of the time.
    fourth: Vec<f64>,
}

/// What a surface has at one time beyond the Hessian.
struct Higher {
    /// `d × m`, the eigenvectors of the propagator across the rigid motions.
    basis: Vec<f64>,
    /// `d × k`, orthonormal rigid motions at the path.
    rigid: Vec<f64>,
    /// `L` of every column of `rigid`.
    turns: Vec<Vec<f64>>,
    /// The derivatives. For a surface that gives products only then come those of
    /// the shorter step alone, the first ones with the third derivatives along the path
    /// from the Hessians, and the first ones with redrawn noise.
    orders: Vec<Orders>,
    noise: Option<Noise>,
}

/// Noise of the products at one time.
struct Noise {
    /// Error of one component.
    size: f64,
    /// What [`Higher::orders`] is made from, and the shorter step of each.
    towers: Vec<Tower>,
    steps: Vec<f64>,
}

struct Time {
    /// Position on the grid of [`MOST`] steps.
    at: usize,
    y: Vec<f64>,
    hessian: Vec<f64>,
    /// See [`Ring::asymmetry`].
    asymmetry: Vec<f64>,
    higher: Option<Higher>,
}

/// Derivatives by `cos φ` of values at `n` equal steps of `φ` from 0 to `π`, row by
/// row. They are those of the polynomial through the values.
fn slopes_in_cosine(n: usize) -> Vec<f64> {
    let last = n - 1;
    let u: Vec<f64> = (0..n)
        .map(|j| rgsafemath_core::cos_certified(PI * j as f64 / last as f64))
        .collect();
    let weight = |j: usize| {
        let end = if j == 0 || j == last { 2.0 } else { 1.0 };
        if j % 2 == 0 {
            end
        } else {
            -end
        }
    };
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in (0..n).filter(|&j| j != i) {
            let slope = weight(i) / weight(j) / (u[i] - u[j]);
            out[i * n + j] = slope;
            out[i * n + i] -= slope;
        }
    }
    out
}

/// The symmetric third derivatives whose contraction with the unit vector `e` is
/// `slope`, and that vanish on three vectors across `e`.
fn with_a_leg_along(e: &[f64], slope: &[f64]) -> Vec<f64> {
    let d = e.len();
    let once = combine(slope, d, e, 1);
    let twice = dot(e, &once);
    let mut out = Vec::with_capacity(d * d * d);
    for a in 0..d {
        for b in 0..d {
            for c in 0..d {
                out.push(
                    e[a] * slope[b * d + c] + e[b] * slope[a * d + c] + e[c] * slope[a * d + b]
                        - e[a] * e[b] * once[c]
                        - e[a] * e[c] * once[b]
                        - e[b] * e[c] * once[a]
                        + e[a] * e[b] * e[c] * twice,
                );
            }
        }
    }
    out
}

/// `T(a,b,·)`.
fn contracted(third: &[f64], a: &[f64], b: &[f64]) -> Vec<f64> {
    let d = a.len();
    let mut out = vec![0.0; d];
    for (a, slab) in a.iter().zip(third.chunks_exact(d * d)) {
        for (b, row) in b.iter().zip(slab.chunks_exact(d)) {
            out.iter_mut().zip(row).for_each(|(o, v)| *o += a * b * v);
        }
    }
    out
}

/// `V⁗(v,v,v,·)` of the symmetric fourth derivatives whose contraction with the
/// unit vector `e` is `slope`, and that vanish on four vectors across `e`.
fn quartic_along(e: &[f64], slope: &[f64], v: &[f64]) -> Vec<f64> {
    let on = dot(e, v);
    let none = contracted(slope, v, v);
    let one = contracted(slope, e, v);
    let two = contracted(slope, e, e);
    let along = dot(&none, v) - 3.0 * on * dot(&one, v) + 3.0 * on * on * dot(&two, v)
        - on.powi(3) * dot(&two, e);
    (0..e.len())
        .map(|k| 3.0 * on * none[k] - 3.0 * on * on * one[k] + on.powi(3) * two[k] + e[k] * along)
        .collect()
}

/// `V‴(v,v,·)` and `V⁗(v,v,v,·)`.
struct Tower {
    cubic: Vec<f64>,
    quartic: Vec<f64>,
}

pub(crate) struct PathDerivatives<'m> {
    motions: &'m [Generator],
    source: Source<'m>,
    root: Vec<f64>,
    steps: usize,
    times: Vec<Time>,
    coupling_only: bool,
    /// See [`Self::width`].
    width: Option<f64>,
    /// The Hessians as measured, where [`Self::keep`] or [`Self::redraw_hessians`] has put
    /// others in their place.
    measured: Vec<Vec<f64>>,
    /// Order at which the cosines of `φ` in the Hessians have faded out, where they do.
    cosines: Option<usize>,
}

/// Weight of the cosine of order `k` where those below `most` are kept. Where the third
/// derivatives of the surface jump, a series with an edge gives wrong second derivatives at the
/// turning points, by nearly as much with twice the times. One that fades out does not.
fn faded(k: usize, most: usize) -> f64 {
    let place = 2.0 * k as f64 / most as f64 - 1.0;
    if place <= 0.0 {
        1.0
    } else if place >= 1.0 {
        0.0
    } else {
        1.0 / (1.0 + rgsafemath_core::exp_certified(1.0 / (1.0 - place) - 1.0 / place))
    }
}

impl<'m> PathDerivatives<'m> {
    /// Of a point at rest.
    pub(crate) fn at_rest(x: &[f64], root: Vec<f64>, motions: &'m [Generator]) -> Self {
        let y = x.iter().zip(&root).map(|(x, r)| x * r).collect();
        Self {
            motions,
            source: Source::Rest,
            root,
            steps: 0,
            times: vec![Time {
                at: 0,
                y,
                hessian: Vec::new(),
                asymmetry: Vec::new(),
                higher: None,
            }],
            coupling_only: false,
            width: None,
            measured: Vec::new(),
            cosines: None,
        }
    }

    pub(crate) fn along(orbit: &'m Orbit, root: Vec<f64>, motions: &'m [Generator]) -> Self {
        Self::of(Source::Orbit(orbit), root, motions)
    }

    /// Of the closed path through `beads`, the distinct beads of an even ring in
    /// mass-weighted coordinates. The ring does not have to be stationary.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn through(beads: Vec<f64>, root: Vec<f64>, motions: &'m [Generator]) -> Self {
        Self::of(Source::Ring(beads), root, motions)
    }

    fn of(source: Source<'m>, root: Vec<f64>, motions: &'m [Generator]) -> Self {
        let mut out = Self {
            motions,
            source,
            root,
            steps: FEWEST,
            times: Vec::new(),
            coupling_only: false,
            width: None,
            measured: Vec::new(),
            cosines: None,
        };
        out.fill();
        out
    }

    /// Leave out the third and fourth derivatives that have no leg along the path.
    pub(crate) fn coupling_only(self) -> Self {
        Self {
            coupling_only: true,
            ..self
        }
    }

    pub(crate) fn has_coupling_only(&self) -> bool {
        self.coupling_only
    }

    /// Take as many times as `other` has.
    pub(crate) fn with_the_steps_of(mut self, other: &Self) -> Self {
        self.steps = other.steps;
        self.cosines = other.cosines;
        self.fill();
        self
    }

    pub(crate) fn times(&self) -> usize {
        self.steps
    }

    /// Order at which the cosines of the Hessians end.
    pub(crate) fn kept(&self) -> usize {
        self.cosines.unwrap_or(self.steps)
    }

    /// Noise of one component of a Hessian in Cartesian coordinates. The displacement of the
    /// products makes the Hessians asymmetric too, but smoothly in time, and that is no noise.
    /// The eighth differences between neighbouring times leave most of it out. What is left
    /// falls with the distance of the times, and noise does not.
    pub(crate) fn error_of_hessians(&self) -> f64 {
        /// The square of a smooth part grows by more than this with twice the distance.
        const FALLS: f64 = 16.0;
        let near = self.eighth_differences(1);
        let square = match self.eighth_differences(2) {
            Some(far) => near.map(|near| (FALLS * near - far) / (FALLS - 1.0)),
            None => near,
        };
        square.unwrap_or(0.0).max(0.0).sqrt()
    }

    /// Mean square of the eighth differences of the asymmetry between every `stride`-th time,
    /// for noise that of one component. `None` where the times are too few.
    fn eighth_differences(&self, stride: usize) -> Option<f64> {
        const WEIGHTS: [f64; 9] = [1.0, -8.0, 28.0, -56.0, 70.0, -56.0, 28.0, -8.0, 1.0];
        const SQUARES: f64 = 12_870.0;
        let (mut squares, mut count) = (0.0, 0_usize);
        for times in self.times.windows((WEIGHTS.len() - 1) * stride + 1) {
            for i in 0..times[0].asymmetry.len() {
                let difference: f64 = (times.iter().step_by(stride).zip(WEIGHTS))
                    .map(|(time, weight)| weight * time.asymmetry[i])
                    .sum();
                squares += difference.powi(2) / SQUARES;
                count += 1;
            }
        }
        (count > 0).then(|| squares / count as f64)
    }

    /// Let the cosines of `φ` in the Hessians fade out between half the order `cosines` and
    /// that. Noise is in all of them, and a second derivative along the path takes the high
    /// ones by the fourth power of the order.
    pub(crate) fn keep(&mut self, cosines: usize) {
        self.cosines = Some(cosines);
        self.put_hessians(None);
    }

    /// Keep all cosines again.
    pub(crate) fn keep_all(&mut self) {
        self.cosines = None;
        self.put_hessians(None);
    }

    /// The Hessians with another error of the measured size on top, one for each `draw`.
    pub(crate) fn redraw_hessians(&mut self, draw: u64) {
        self.put_hessians(Some(draw));
    }

    /// Take the noise of [`Self::redraw_hessians`] away.
    pub(crate) fn as_measured(&mut self) {
        self.put_hessians(None);
    }

    fn put_hessians(&mut self, draw: Option<u64>) {
        let (d, last) = (self.root.len(), self.steps);
        if self.measured.is_empty() {
            self.measured = self.times.iter().map(|time| time.hessian.clone()).collect();
        }
        let mut values = self.measured.clone();
        if let Some(draw) = draw {
            let size = self.error_of_hessians();
            for (value, time) in values.iter_mut().zip(&self.times) {
                let mut state = size.to_bits() ^ (draw << 32) ^ time.at as u64;
                for a in 0..d {
                    for b in 0..=a {
                        // One product alone gives a diagonal value, and two the others.
                        let own = if a == b { SQRT_2 * size } else { size };
                        let error = random_sign(&mut state, own) / (self.root[a] * self.root[b]);
                        value[a * d + b] += error;
                        if a != b {
                            value[b * d + a] += error;
                        }
                    }
                }
            }
        }
        if let Some(most) = self.cosines {
            let end = |m: usize| if m == 0 || m == last { 0.5 } else { 1.0 };
            let cosines: Vec<f64> = (0..2 * last)
                .map(|m| rgsafemath_core::cos_certified(PI * m as f64 / last as f64))
                .collect();
            let views: Vec<&[f64]> = values.iter().map(|value| &value[..]).collect();
            values = (0..=last)
                .map(|i| {
                    let weights: Vec<f64> = (0..=last)
                        .map(|j| {
                            let sum: f64 = (0..=most)
                                .map(|k| {
                                    let at = |m: usize| cosines[k * m % (2 * last)];
                                    (if k == 0 || k == last { 0.5 } else { 1.0 })
                                        * faded(k, most)
                                        * at(i)
                                        * at(j)
                                })
                                .sum();
                            2.0 * end(j) * sum / last as f64
                        })
                        .collect();
                    weighted(&weights, &views)
                })
                .collect();
        }
        for (time, value) in self.times.iter_mut().zip(values) {
            time.hessian = value;
            time.higher = None;
        }
    }

    /// Mass-weighted positions of the distinct beads of a ring on the path.
    pub(crate) fn beads(&self, times: &BeadTimes) -> Result<Vec<f64>, SiError> {
        let mut out = Vec::with_capacity(times.n * self.root.len());
        for angle in times.angles() {
            match &self.source {
                Source::Rest => out.extend_from_slice(&self.times[0].y),
                Source::Orbit(orbit) => {
                    let x = orbit.at(angle)?;
                    out.extend(x.iter().zip(&self.root).map(|(x, r)| x * r));
                }
                Source::Ring(beads) => out.extend(self.between(beads, angle)),
            }
        }
        Ok(out)
    }

    /// First and second derivatives of an orbit by the angle `2πτ/β` at the beads,
    /// in mass-weighted coordinates. `None` for a path that is no orbit.
    pub(crate) fn motion(&self, times: &BeadTimes) -> Result<Option<[Vec<f64>; 2]>, SiError> {
        let Source::Orbit(orbit) = &self.source else {
            return Ok(None);
        };
        let mut out = [Vec::new(), Vec::new()];
        for angle in times.angles() {
            let phi = orbit.map.forward(angle)?;
            let at = orbit.map.inverse(phi)?;
            let first = orbit.derivative_mapped(phi, 1);
            let second = orbit.derivative_mapped(phi, 2);
            for ((first, second), root) in first.iter().zip(second).zip(&self.root) {
                out[0].push(root * first / at.g);
                out[1].push(root * (second - first * at.g_phi / at.g) / (at.g * at.g));
            }
        }
        Ok(Some(out))
    }

    fn between(&self, beads: &[f64], angle: f64) -> Vec<f64> {
        let d = self.root.len();
        let mut out = vec![0.0; d];
        for (w, bead) in cosine_weights(angle, beads.len() / d)
            .iter()
            .zip(beads.chunks_exact(d))
        {
            out.iter_mut().zip(bead).for_each(|(o, v)| *o += w * v);
        }
        out
    }

    fn fill(&mut self) {
        let stride = MOST / self.steps;
        for at in (0..=MOST).step_by(stride) {
            if self.times.iter().any(|time| time.at == at) {
                continue;
            }
            let phi = PI * at as f64 / MOST as f64;
            let y = match &self.source {
                Source::Rest => return,
                Source::Orbit(orbit) => (orbit.at_mapped(phi).iter().zip(&self.root))
                    .map(|(x, r)| x * r)
                    .collect(),
                Source::Ring(beads) => self.between(beads, phi),
            };
            self.times.push(Time {
                at,
                y,
                hessian: Vec::new(),
                asymmetry: Vec::new(),
                higher: None,
            });
        }
        self.times.sort_by_key(|time| time.at);
    }

    pub(crate) fn can_refine(&self) -> bool {
        let most = if self.coupling_only {
            MOST_OF_COUPLING
        } else {
            MOST
        };
        !matches!(self.source, Source::Rest) && 2 * self.steps <= most
    }

    /// Halve the steps. `false` where they are the finest.
    pub(crate) fn refine(&mut self) -> bool {
        if !self.can_refine() {
            return false;
        }
        self.steps *= 2;
        self.measured.clear();
        self.fill();
        true
    }

    /// Weights of the times in the values at the beads, row by row.
    pub(crate) fn to_beads(&self, beads: &BeadTimes) -> Result<Vec<f64>, SiError> {
        if matches!(self.source, Source::Rest) {
            return Ok(vec![1.0; beads.n]);
        }
        let steps = self.steps;
        let at = |m: usize| PI * m as f64 / steps as f64;
        let mut out = Vec::with_capacity(beads.n * (steps + 1));
        for angle in beads.angles() {
            let phi = match &self.source {
                Source::Orbit(orbit) => orbit.map.forward(angle)?,
                _ => angle,
            };
            let halved = |m: usize| if m == 0 || m == steps { 0.5 } else { 1.0 };
            out.extend(barycentric(phi, (0..=steps).map(|m| (at(m), halved(m)))));
        }
        Ok(out)
    }

    /// Weights of the times in the mean of a value over the beads, by the trapezoidal
    /// rule over imaginary time. It converges as fast as the interpolation where the value
    /// is smooth, and averages over narrow peaks that a few beads can miss.
    pub(crate) fn mean_over_beads(&self, beads: &BeadTimes) -> Result<Vec<f64>, SiError> {
        let end = |m: usize| if m == 0 || m == self.steps { 0.5 } else { 1.0 };
        let mut out = Vec::with_capacity(self.times.len());
        for (m, time) in self.times.iter().enumerate() {
            let phi = PI * time.at as f64 / MOST as f64;
            let (angle, rate) = match &self.source {
                Source::Rest => return Ok(vec![1.0]),
                Source::Orbit(orbit) => {
                    let at = orbit.map.inverse(phi)?;
                    (at.theta, at.g)
                }
                Source::Ring(_) => (phi, 1.0),
            };
            let (_, beads_over_time) = beads.label_at(angle);
            out.push(end(m) * rate * beads_over_time / self.steps as f64);
        }
        Ok(out)
    }

    /// Weights of the beads in the values at the times, row by row. At rest one bead
    /// stands for all.
    pub(crate) fn beads_to_times(&self, beads: &BeadTimes) -> Result<Vec<f64>, SiError> {
        let mut out = Vec::with_capacity(beads.n * self.times.len());
        for time in &self.times {
            let phi = PI * time.at as f64 / MOST as f64;
            let angle = match &self.source {
                Source::Rest => return Ok(vec![1.0]),
                Source::Orbit(orbit) => orbit.map.inverse(phi)?.theta,
                Source::Ring(_) => phi,
            };
            out.extend(cosine_weights(beads.label_at(angle).0, beads.n));
        }
        Ok(out)
    }

    /// Mass-weighted Hessians at the times.
    pub(crate) fn hessians<P: Pes>(
        &mut self,
        ring: &mut Ring<'_, P>,
    ) -> Result<Vec<&[f64]>, SiError> {
        let missing: Vec<usize> = (0..self.times.len())
            .filter(|&i| self.times[i].hessian.is_empty())
            .collect();
        if !missing.is_empty() {
            let y: Vec<f64> = missing
                .iter()
                .flat_map(|&i| self.times[i].y.clone())
                .collect();
            let found = ring.hessians(&ring.cartesian(&y), missing.len())?;
            let asymmetry = std::mem::take(&mut ring.asymmetry);
            for ((i, hessian), asymmetry) in missing.into_iter().zip(found).zip(asymmetry) {
                self.times[i].hessian = hessian;
                self.times[i].asymmetry = asymmetry;
            }
            if self.cosines.is_some() {
                self.put_hessians(None);
            }
        }
        Ok(self.times.iter().map(|time| &time.hessian[..]).collect())
    }

    /// Measure the third and fourth derivatives where they are missing. `own` are
    /// the propagators of the times to themselves, `d × d`.
    pub(crate) fn measure<P: Pes>(
        &mut self,
        ring: &mut Ring<'_, P>,
        own: &[Vec<f64>],
    ) -> Result<(), SiError> {
        self.hessians(ring)?;
        if self.coupling_only {
            return self.couple(own);
        }
        let missing: Vec<usize> = (0..self.times.len())
            .filter(|&i| self.times[i].higher.is_none())
            .collect();
        let mut frames = Vec::with_capacity(missing.len());
        if missing.is_empty() {
            return Ok(());
        }
        let of_product = ring.surface().product_step();
        if self.width.is_none() {
            self.width = self.width_from_hessians()?;
        }
        let mut wanted = Vec::with_capacity(missing.len());
        for &i in &missing {
            let frame = self.frame(&self.times[i].y, &own[i])?;
            let along = sums_of_pairs(&columns(&frame.0, self.root.len()));
            let steps = self.steps_of(i, &along, Some(&own[i]), of_product)?;
            wanted.push(Wanted {
                time: i,
                along,
                steps,
            });
            frames.push(frame);
        }
        let towers = self.towers(ring, &wanted, true)?;
        for (((i, (basis, rigid, turns)), (mut towers, size)), wanted) in
            (missing.into_iter().zip(frames).zip(towers)).zip(wanted)
        {
            let orders = (towers.iter())
                .map(|towers| self.orders(&self.times[i].hessian, &basis, &rigid, &turns, towers))
                .collect();
            let noise = size.map(|size| Noise {
                size,
                towers: towers.swap_remove(0),
                steps: wanted.steps,
            });
            self.times[i].higher = Some(Higher {
                basis,
                rigid,
                turns,
                orders,
                noise,
            });
        }
        if self.has_shorter() {
            self.along_from_hessians()?;
        }
        Ok(())
    }

    /// Unit tangents of the path and its length for each unit of `cos φ`, at the times.
    fn tangents(&self, slopes: &[f64]) -> Result<Vec<(Vec<f64>, f64)>, SiError> {
        let positions: Vec<&[f64]> = self.times.iter().map(|time| &time.y[..]).collect();
        (slopes.chunks_exact(positions.len()))
            .map(|weights| {
                let mut tangent = weighted(weights, &positions);
                let speed = length(&tangent);
                if speed == 0.0 {
                    return Err(SiError::runtime("the path has no direction at one time"));
                }
                tangent.iter_mut().for_each(|v| *v /= speed);
                Ok((tangent, speed))
            })
            .collect()
    }

    /// The length over which the curvature of the surface along the path changes, in
    /// mass-weighted coordinates: `√(|V″|/|V⁗|)` with the largest of each on the path.
    /// It is 0.35 of the width `a` of a barrier `1/cosh²(s/a)`. `None` at rest.
    pub(crate) fn width(&self) -> Option<f64> {
        self.width
    }

    /// A point at rest takes the width of a path over it.
    pub(crate) fn set_width(&mut self, width: Option<f64>) {
        self.width = width;
    }

    fn width_from_hessians(&self) -> Result<Option<f64>, SiError> {
        if matches!(self.source, Source::Rest) {
            return Ok(None);
        }
        let d = self.root.len();
        let slopes = slopes_in_cosine(self.times.len());
        let tangents = self.tangents(&slopes)?;
        let slope = |values: &[f64]| -> Vec<f64> {
            (slopes.chunks_exact(values.len()).zip(&tangents))
                .map(|(weights, (_, speed))| dot(weights, values) / speed)
                .collect()
        };
        let most = |values: &[f64]| values.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        let curvature: Vec<f64> = (self.times.iter().zip(&tangents))
            .map(|(time, (e, _))| dot(e, &combine(&time.hessian, d, e, 1)))
            .collect();
        let fourth = most(&slope(&slope(&curvature)));
        let width = (most(&curvature) / fourth).sqrt();
        Ok(width.is_finite().then_some(width))
    }

    /// The shorter step in bohr along each vector `along` at one time. `own` is the
    /// propagator of the time to itself, where it is known, and `of_product` the
    /// [`Pes::product_step`].
    fn steps_of(
        &self,
        at: usize,
        along: &[Vec<f64>],
        own: Option<&[f64]>,
        of_product: Option<f64>,
    ) -> Result<Vec<f64>, SiError> {
        let d = self.root.len();
        let tangent = match self.width {
            None => None,
            Some(_) if matches!(self.source, Source::Rest) => {
                let vectors = linalg::eigh(&self.times[at].hessian, d)?.1;
                Some(vectors.iter().step_by(d).copied().collect())
            }
            Some(_) => {
                let slopes = slopes_in_cosine(self.times.len());
                Some(self.tangents(&slopes)?.swap_remove(at).0)
            }
        };
        let step = |v: &Vec<f64>| {
            let bohr = length(&self.light(v)).max(f64::MIN_POSITIVE);
            let mut step = STEP;
            if let Some((width, tangent)) = self.width.zip(tangent.as_ref()) {
                let part: f64 = dot(v, tangent);
                step = step.min(OF_WIDTH * width * bohr / part.abs().max(f64::MIN_POSITIVE));
            }
            if let Some(own) = own {
                let square = dot(v, &combine(own, d, v, 1)) / dot(v, v);
                if square > 0.0 {
                    let amplitude = square.sqrt() * bohr / length(v);
                    step = step.min(OF_AMPLITUDE * amplitude);
                }
            }
            let least = of_product.map_or(0.0, |own| OF_PRODUCT * own);
            step.max(least).clamp(SMALLEST * STEP, STEP)
        };
        Ok(along.iter().map(step).collect())
    }

    /// Put the third derivatives along the path as the change of the Hessians gives
    /// them beside those of the difference steps. A step that is long for the surface
    /// shows in what the sum changes by.
    fn along_from_hessians(&mut self) -> Result<(), SiError> {
        let d = self.root.len();
        if matches!(self.source, Source::Rest) {
            for higher in self
                .times
                .iter_mut()
                .filter_map(|time| time.higher.as_mut())
            {
                let same = higher.orders[0].clone();
                higher.orders.truncate(FROM_HESSIANS);
                higher.orders.push(same);
            }
            return Ok(());
        }
        let slopes = slopes_in_cosine(self.times.len());
        let tangents = self.tangents(&slopes)?;
        let hessians: Vec<&[f64]> = self.times.iter().map(|time| &time.hessian[..]).collect();
        let of_hessians: Vec<Vec<f64>> = (slopes.chunks_exact(self.times.len()))
            .map(|weights| weighted(weights, &hessians))
            .collect();
        for ((time, mut slope), (e, speed)) in self.times.iter_mut().zip(of_hessians).zip(tangents)
        {
            let Some(higher) = time.higher.as_mut() else {
                continue;
            };
            let best = &higher.orders[0];
            for (slope, slab) in slope.iter_mut().zip(0..d * d) {
                let own: f64 = (0..d).map(|a| e[a] * best.third[a * d * d + slab]).sum();
                *slope = *slope / speed - own;
            }
            let mut orders = best.clone();
            (orders.third.iter_mut().zip(with_a_leg_along(&e, &slope)))
                .for_each(|(third, change)| *third += change);
            higher.orders.truncate(FROM_HESSIANS);
            higher.orders.push(orders);
        }
        Ok(())
    }

    /// The derivatives with a leg along the path, from the Hessians. The path turns
    /// back at both ends, so it and the Hessians are smooth in `cos φ`.
    fn couple(&mut self, own: &[Vec<f64>]) -> Result<(), SiError> {
        let (d, n) = (self.root.len(), self.times.len());
        let slopes = slopes_in_cosine(n);
        let change = |values: &[&[f64]], i: usize| weighted(&slopes[i * n..(i + 1) * n], values);
        let path = self.tangents(&slopes)?;
        let hessians: Vec<&[f64]> = self.times.iter().map(|time| &time.hessian[..]).collect();
        let mut thirds = Vec::with_capacity(n);
        for (i, (tangent, speed)) in path.iter().enumerate() {
            let mut slope = change(&hessians, i);
            slope.iter_mut().for_each(|v| *v /= speed);
            thirds.push(with_a_leg_along(tangent, &slope));
        }
        let views: Vec<&[f64]> = thirds.iter().map(|third| &third[..]).collect();
        let mut found = Vec::with_capacity(n);
        for (i, (tangent, speed)) in path.iter().enumerate() {
            let mut slope = change(&views, i);
            slope.iter_mut().for_each(|v| *v /= speed);
            let (basis, rigid, turns) = self.frame(&self.times[i].y, &own[i])?;
            let towers: Vec<Tower> = (sums_of_pairs(&columns(&basis, d)).iter())
                .map(|v| Tower {
                    cubic: contracted(&thirds[i], v, v),
                    quartic: quartic_along(tangent, &slope, v),
                })
                .collect();
            let orders = self.orders(&self.times[i].hessian, &basis, &rigid, &turns, &towers);
            found.push(Higher {
                basis,
                rigid,
                turns,
                orders: vec![orders],
                noise: None,
            });
        }
        for (time, higher) in self.times.iter_mut().zip(found) {
            time.higher = Some(higher);
        }
        Ok(())
    }

    /// Whether [`Self::third`] and [`Self::fourth`] have the values of the shorter
    /// step alone at `which = 1`.
    pub(crate) fn has_shorter(&self) -> bool {
        (self.times.iter()).all(|time| time.higher.as_ref().is_some_and(|own| own.orders.len() > 1))
    }

    /// Add noise of the measured size to the derivatives, another one for each
    /// `draw`. [`Self::third`] and [`Self::fourth`] have them at [`REDRAWN`].
    /// `false` for a surface without noise.
    pub(crate) fn redraw(&mut self, draw: u64) -> bool {
        let d = self.root.len();
        for i in 0..self.times.len() {
            let time = &self.times[i];
            let Some((own, noise)) =
                (time.higher.as_ref()).and_then(|own| own.noise.as_ref().map(|noise| (own, noise)))
            else {
                return false;
            };
            // The size is another one on every path.
            let mut state = noise.size.to_bits() ^ (draw << 32) ^ time.at as u64;
            let mut sign = || random_sign(&mut state, noise.size);
            let entries: Vec<f64> = (0..d * d).map(|_| sign()).collect();
            let hessian: Vec<f64> = (0..d * d)
                .map(|ab| {
                    let (a, b) = (ab / d, ab % d);
                    0.5 * (entries[ab] + entries[b * d + a]) / (self.root[a] * self.root[b])
                })
                .collect();
            let towers: Vec<Tower> = (sums_of_pairs(&columns(&own.basis, d)).iter())
                .zip(noise.towers.iter().zip(&noise.steps))
                .map(|(v, (known, step))| {
                    let products: [Vec<f64>; 4] =
                        std::array::from_fn(|_| self.root.iter().map(|r| sign() / r).collect());
                    let here = combine(&hessian, d, v, 1);
                    let size = length(&self.light(v)).max(f64::MIN_POSITIVE);
                    let mut noisy = steps(&here, size, *step, &products).0;
                    let all = noisy.cubic.iter_mut().chain(&mut noisy.quartic);
                    all.zip(known.cubic.iter().chain(&known.quartic))
                        .for_each(|(v, known)| *v += known);
                    noisy
                })
                .collect();
            let orders = self.orders(&time.hessian, &own.basis, &own.rigid, &own.turns, &towers);
            if let Some(own) = &mut self.times[i].higher {
                own.orders.truncate(REDRAWN);
                own.orders.push(orders);
            }
        }
        true
    }

    fn light(&self, v: &[f64]) -> Vec<f64> {
        v.iter().zip(&self.root).map(|(v, r)| v / r).collect()
    }

    fn higher(&self) -> impl Iterator<Item = &Higher> {
        self.times.iter().filter_map(|time| time.higher.as_ref())
    }

    pub(crate) fn third(&self, which: usize) -> Vec<&[f64]> {
        self.higher()
            .map(|own| &own.orders[which].third[..])
            .collect()
    }

    /// `V⁗ : a ⊗ b` at every time, for symmetric `a` and `b` of `d × d`. One of
    /// them has to be close to diagonal in the basis of the time.
    pub(crate) fn fourth(&self, which: usize, a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<f64> {
        (self.higher().zip(a.iter().zip(b)))
            .map(|(own, (a, b))| own.fourth(which, a, b))
            .collect()
    }

    /// `V⁗(v_s,v_s,v_t,v_t)` at every time, `p × p` for `p` vectors.
    pub(crate) fn fourth_of_vectors<P: Pes>(
        &self,
        ring: &mut Ring<'_, P>,
        vectors: &[Vec<Vec<f64>>],
    ) -> Result<Vec<Vec<f64>>, SiError> {
        let of_product = ring.surface().product_step();
        let mut sizes = Vec::with_capacity(vectors.len());
        let mut wanted = Vec::with_capacity(vectors.len());
        for (i, vectors) in vectors.iter().enumerate() {
            let size: Vec<f64> = vectors.iter().map(|v| dot(v, v).sqrt()).collect();
            let units: Vec<Vec<f64>> = (vectors.iter().zip(&size))
                .map(|(v, s)| v.iter().map(|v| v / s.max(f64::MIN_POSITIVE)).collect())
                .collect();
            sizes.push(size);
            let along = sums_of_pairs(&units);
            let steps = self.steps_of(i, &along, None, of_product)?;
            wanted.push(Wanted {
                time: i,
                along,
                steps,
            });
        }
        let towers = self.towers(ring, &wanted, false)?;
        let mut out = Vec::with_capacity(vectors.len());
        for ((size, wanted), towers) in sizes.iter().zip(&wanted).zip(&towers) {
            let (p, towers, along) = (size.len(), &towers.0[0], &wanted.along);
            let mut value = vec![0.0; p * p];
            for s in 0..p {
                value[s * p + s] = dot(&towers[s].quartic, &along[s]) * size[s].powi(4);
                for t in 0..s {
                    let both = &towers[pair(p, s, t)].quartic;
                    let mixed: f64 = (0..both.len())
                        .map(|c| {
                            let split = both[c] - towers[s].quartic[c] - towers[t].quartic[c];
                            split / 3.0 * along[t][c] - towers[t].quartic[c] * along[s][c]
                        })
                        .sum();
                    value[s * p + t] = mixed * (size[s] * size[t]).powi(2);
                    value[t * p + s] = value[s * p + t];
                }
            }
            out.push(value);
        }
        Ok(out)
    }

    /// Refuses a molecule with three rotations that has only two at `y`.
    fn keeps_its_turns(&self, y: &[f64]) -> Result<(), SiError> {
        let turns = self.motions.iter().filter(|m| m.turn.is_some()).count();
        if turns == 3 && MolecularLine::through(&self.light(y))?.off_axis < ALMOST_STRAIGHT {
            return Err(SiError::runtime(format!(
                "the path passes a shape in which all atoms of the bent molecule lie within \
                 {ALMOST_STRAIGHT:.0e} bohr of one line. It loses a rotation there, and the \
                 first order has no value"
            )));
        }
        Ok(())
    }

    /// The basis across the rigid motions at `y`, those motions and their turns.
    #[allow(clippy::type_complexity)]
    fn frame(
        &self,
        y: &[f64],
        own: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<Vec<f64>>), SiError> {
        self.keeps_its_turns(y)?;
        let (d, k) = (y.len(), self.motions.len());
        let m = d - k;
        let mut rigid = Vec::new();
        let mut turns = Vec::new();
        let mut across = linalg::eye(d);
        if k > 0 {
            let at: Vec<Vec<f64>> = self.motions.iter().map(|motion| motion.at(y)).collect();
            let columns: Vec<f64> = (0..d).flat_map(|i| at.iter().map(move |g| g[i])).collect();
            // Orthonormal combinations of the motions, each with its own turn.
            let (values, vectors) = linalg::eigh(&gram(&columns, k, &columns, k), k)?;
            let mut mix = vectors;
            for row in mix.chunks_exact_mut(k) {
                row.iter_mut()
                    .zip(&values)
                    .for_each(|(v, s)| *v /= s.sqrt());
            }
            if mix.iter().any(|v| !v.is_finite()) {
                return Err(SiError::runtime("a rigid motion of the path vanishes"));
            }
            rigid = combine(&columns, k, &mix, k);
            for c in 0..k {
                let mut turn = vec![0.0; d * d];
                for (b, motion) in self.motions.iter().enumerate() {
                    if let Some(own) = &motion.turn {
                        let weight = mix[b * k + c];
                        turn.iter_mut().zip(own).for_each(|(t, v)| *t += weight * v);
                    }
                }
                turns.push(turn);
            }
            // The null space of the projector comes first.
            let projector = combine(&rigid, k, &transposed(&rigid, d, k), d);
            across = linalg::eigh(&projector, d)?.1;
        }
        let across: Vec<f64> = (across.chunks_exact(d))
            .flat_map(|row| row[..m].iter().copied())
            .collect();
        let inside = gram(&across, m, &combine(own, d, &across, m), m);
        let (_, vectors) = linalg::eigh(&inside, m)?;
        Ok((combine(&across, m, &vectors, m), rigid, turns))
    }

    /// The towers of every direction at every time, one list for each step, and
    /// the error of one component of the products. That takes more of them, and
    /// only `noise` asks for it.
    #[allow(clippy::type_complexity)]
    fn towers<P: Pes>(
        &self,
        ring: &mut Ring<'_, P>,
        wanted: &[Wanted],
        noise: bool,
    ) -> Result<Vec<(Vec<Vec<Tower>>, Option<f64>)>, SiError> {
        let d = self.root.len();
        let Some(first) = wanted.first() else {
            return Ok(Vec::new());
        };
        let light = |v: &[f64]| self.light(v);
        let calls: usize = wanted.iter().map(|wanted| wanted.along.len()).sum();
        if gives_jets(ring.surface(), &light(&self.times[first.time].y)) {
            let mut out = Vec::with_capacity(wanted.len());
            for Wanted { time, along, .. } in wanted {
                let x = light(&self.times[*time].y);
                let mut towers = Vec::with_capacity(along.len());
                for v in along {
                    let jet = ring.surface().directional(&x, &light(v))?;
                    towers.push(Tower {
                        cubic: light(&jet.cubic),
                        quartic: light(&jet.quartic),
                    });
                }
                out.push((vec![towers], None));
            }
            ring.hvps += calls as u64;
            return Ok(out);
        }
        let mut points = Vec::with_capacity(calls * SHIFTS.len() * d);
        let mut directions = Vec::with_capacity(points.capacity());
        let mut ask = |x: &[f64], unit: &[f64], shift: f64| {
            points.extend(x.iter().zip(unit).map(|(x, v)| x + shift * v));
            directions.extend_from_slice(unit);
        };
        let unit = |v: &[f64]| -> (Vec<f64>, f64) {
            let v = light(v);
            let size = length(&v).max(f64::MIN_POSITIVE);
            (v.iter().map(|v| v / size).collect(), size)
        };
        for Wanted { time, along, steps } in wanted {
            let x = light(&self.times[*time].y);
            for (v, step) in along.iter().zip(steps) {
                let unit = unit(v).0;
                (SHIFTS.iter()).for_each(|shift| ask(&x, &unit, shift * step));
            }
        }
        // Along the softest vector, where the step errs least.
        let softest = (d - self.motions.len()).checked_sub(1).filter(|_| noise);
        if let Some(softest) = softest {
            for Wanted { time, along, steps } in wanted {
                let x = light(&self.times[*time].y);
                let unit = unit(&along[softest]).0;
                for shift in [BETWEEN, -BETWEEN] {
                    ask(&x, &unit, shift * steps[softest]);
                }
            }
        }
        let count = points.len() / d;
        let products = ring.surface().products(&points, &directions, count, d, 1)?;
        ring.hvps += count as u64;
        let (own, between) = products.split_at(calls * SHIFTS.len() * d);
        let mut products = own.chunks_exact(SHIFTS.len() * d);
        let mut between = between.chunks_exact(2 * d);
        let mut out = Vec::with_capacity(wanted.len());
        for Wanted {
            time,
            along,
            steps: own,
        } in wanted
        {
            let hessian = &self.times[*time].hessian;
            let of_time: Vec<&[f64]> = products.by_ref().take(along.len()).collect();
            let (best, short) = (along.iter().zip(own).zip(&of_time))
                .map(|((v, step), four)| {
                    let four: Vec<Vec<f64>> = four.chunks_exact(d).map(light).collect();
                    steps(&combine(hessian, d, v, 1), unit(v).1, *step, &four)
                })
                .unzip::<_, _, Vec<_>, Vec<_>>();
            let size = softest.zip(between.next()).map(|(softest, between)| {
                let size = unit(&along[softest]).1;
                let here: Vec<f64> = (combine(hessian, d, &along[softest], 1).iter())
                    .zip(&self.root)
                    .map(|(h, root)| h * root / size)
                    .collect();
                noise_of(&here, of_time[softest], between)
            });
            out.push((vec![best, short], size));
        }
        Ok(out)
    }

    /// The derivatives from the towers along [`sums_of_pairs`] of `basis`.
    fn orders(
        &self,
        hessian: &[f64],
        basis: &[f64],
        rigid: &[f64],
        turns: &[Vec<f64>],
        towers: &[Tower],
    ) -> Orders {
        let (d, k) = (self.root.len(), turns.len());
        let m = d - k;
        // Every vector in the basis of the time.
        let inside = |v: &[f64]| gram(v, 1, basis, m);
        let cubic: Vec<Vec<f64>> = towers.iter().map(|own| inside(&own.cubic)).collect();
        let quartic: Vec<Vec<f64>> = towers.iter().map(|own| inside(&own.quartic)).collect();
        let two = |s: usize, t: usize, u: usize| {
            if s == t {
                cubic[s][u]
            } else {
                0.5 * (cubic[pair(m, s, t)][u] - cubic[s][u] - cubic[t][u])
            }
        };
        // First the third derivatives in the basis and the rigid motions.
        let whole: Vec<f64> = (0..d)
            .flat_map(|i| {
                let row = basis[i * m..(i + 1) * m].iter();
                row.chain(&rigid[i * k..(i + 1) * k]).copied()
            })
            .collect();
        let mut third = vec![0.0; d * d * d];
        for s in 0..m {
            for t in 0..m {
                for u in 0..m {
                    third[(s * d + t) * d + u] = (two(s, t, u) + two(t, u, s) + two(u, s, t)) / 3.0;
                }
            }
        }
        for (c, turn) in turns.iter().enumerate() {
            let left = combine(turn, d, hessian, d);
            let right = combine(hessian, d, turn, d);
            let slab: Vec<f64> = left.iter().zip(&right).map(|(l, r)| l - r).collect();
            let slab = gram(&whole, d, &combine(&slab, d, &whole, d), d);
            for a in 0..d {
                for b in 0..d {
                    let value = slab[a * d + b];
                    third[((m + c) * d + a) * d + b] = value;
                    third[(a * d + m + c) * d + b] = value;
                    third[(a * d + b) * d + m + c] = value;
                }
            }
        }
        let shared = |s: usize, t: usize, u: usize| {
            let both = |which: &[f64]| which[u];
            (both(&quartic[pair(m, s, t)]) - both(&quartic[s]) - both(&quartic[t])) / 3.0
        };
        let mut fourth = vec![0.0; m * m * m];
        for s in 0..m {
            for t in 0..m {
                for u in 0..m {
                    fourth[(s * m + t) * m + u] = if t == s {
                        quartic[s][u]
                    } else if u == s {
                        quartic[s][t]
                    } else if t == u {
                        0.5 * (shared(s, t, s) - quartic[s][t] + shared(s, t, t) - quartic[t][s])
                    } else {
                        0.5 * (shared(s, t, u) + shared(s, u, t) - shared(t, u, s))
                    };
                }
            }
        }
        Orders {
            third: turned(&third, &whole, d),
            fourth,
        }
    }
}

impl Higher {
    fn fourth(&self, which: usize, a: &[f64], b: &[f64]) -> f64 {
        let k = self.turns.len();
        let m = self.basis.len() / (self.basis.len() + self.rigid.len()).isqrt();
        let d = m + k;
        let inside = |g: &[f64]| gram(&self.basis, m, &combine(g, d, &self.basis, m), m);
        let mut sum = self.fourth_inside(which, &inside(a), &inside(b));
        if k == 0 {
            return sum;
        }
        // `V⁗ : a ⊗ b` less `V⁗ : PaP ⊗ PbP` is that of `R_a ⊗ b` and of
        // `PaP ⊗ R_b`, with `R` what has a rigid leg.
        let across: Vec<f64> = {
            let projector = combine(&self.basis, m, &transposed(&self.basis, d, m), d);
            combine(&projector, d, &combine(a, d, &projector, d), d)
        };
        sum += self.fourth_rigid(which, a, b);
        sum + self.fourth_rigid(which, b, &across)
    }

    /// Every term of `V⁗ : a ⊗ b` but those with four different vectors.
    fn fourth_inside(&self, which: usize, a: &[f64], b: &[f64]) -> f64 {
        let fourth = &self.orders[which].fourth;
        let m = a.len().isqrt();
        let mut sum = 0.0;
        for s in 0..m {
            let own = &fourth[s * m * m..(s + 1) * m * m];
            sum += a[s * m + s] * dot(own, b);
            for t in 0..m {
                for u in 0..m {
                    let value = own[t * m + u];
                    if t != u {
                        sum += b[s * m + s] * value * a[t * m + u];
                    }
                    if t == s || u == s {
                        continue;
                    }
                    let shared = value * a[s * m + t] * b[s * m + u];
                    sum += if t == u { 2.0 * shared } else { 4.0 * shared };
                }
            }
        }
        sum
    }

    /// `V⁗ : R ⊗ b` with `R` the part of `a` that has a rigid leg.
    fn fourth_rigid(&self, which: usize, a: &[f64], b: &[f64]) -> f64 {
        let (k, third) = (self.turns.len(), &self.orders[which].third);
        let d = b.len().isqrt();
        let half = combine(a, d, &self.rigid, k);
        let corner = gram(&self.rigid, k, &half, k);
        let inside = combine(&self.rigid, k, &corner, k);
        let loops: Vec<f64> = third.chunks_exact(d * d).map(|slab| dot(slab, b)).collect();
        let mut sum = 0.0;
        for (c, turn) in self.turns.iter().enumerate() {
            let w: Vec<f64> = (0..d)
                .map(|i| half[i * k + c] - 0.5 * inside[i * k + c])
                .collect();
            let moved = combine(turn, d, b, d);
            let along: f64 = (third.chunks_exact(d * d).zip(&w))
                .map(|(slab, w)| w * dot(slab, &moved))
                .sum();
            sum -= 2.0 * (dot(&loops, &combine(turn, d, &w, 1)) + 2.0 * along);
        }
        sum
    }
}

/// Displacements of the products of one tower, in units of its shorter step.
const SHIFTS: [f64; 4] = [1.0, -1.0, 2.0, -2.0];

/// The tower along a vector that is `size` long as a displacement, and that of the
/// shorter step alone. `here` is the Hessian times the vector, and `products` are
/// those along the unit displacement at [`SHIFTS`] of `step`.
fn steps(here: &[f64], size: f64, step: f64, products: &[Vec<f64>]) -> (Tower, Tower) {
    let tower = |plus: &[f64], minus: &[f64], step: f64| {
        let cubic = (plus.iter().zip(minus)).map(|(p, m)| size * size * (p - m) / (2.0 * step));
        let quartic = (plus.iter().zip(minus).zip(here))
            .map(|((p, m), h)| size.powi(3) * (p + m - 2.0 * h / size) / (step * step));
        Tower {
            cubic: cubic.collect(),
            quartic: quartic.collect(),
        }
    };
    let short = tower(&products[0], &products[1], step);
    let long = tower(&products[2], &products[3], 2.0 * step);
    let better = |a: &[f64], b: &[f64]| -> Vec<f64> {
        a.iter().zip(b).map(|(a, b)| a + (a - b) / 3.0).collect()
    };
    let best = Tower {
        cubic: better(&short.cubic, &long.cubic),
        quartic: better(&short.quartic, &long.quartic),
    };
    (best, short)
}

/// Error of one component of a product, from those at the displacements 1, −1, 2,
/// −2, [`BETWEEN`] and −[`BETWEEN`] times the shorter step. `here` is the one without a
/// displacement, from two Hessian entries each.
fn noise_of(here: &[f64], four: &[f64], between: &[f64]) -> f64 {
    let d = here.len();
    let pairs = [(four, 0, 1.0), (between, 0, BETWEEN), (four, 2 * d, 2.0)];
    let mut squares = 0.0;
    let (mut of_odd, mut of_even) = (0.0, 0.0);
    let mut of_here = 0.0;
    for ((_, _, step), weight) in pairs.iter().zip(ONLY_NOISE) {
        of_odd += 2.0 * (weight / (2.0 * step)).powi(2);
        of_even += 2.0 * (weight / (step * step)).powi(2);
        of_here -= 2.0 * weight / (step * step);
    }
    of_even += 0.5 * of_here * of_here;
    for i in 0..d {
        let (mut odd, mut even) = (0.0, of_here * here[i]);
        for ((from, first, step), weight) in pairs.iter().zip(ONLY_NOISE) {
            let (plus, minus) = (from[first + i], from[first + d + i]);
            odd += weight * (plus - minus) / (2.0 * step);
            even += weight * (plus + minus) / (step * step);
        }
        squares += odd * odd / of_odd + even * even / of_even;
    }
    (squares / (2 * d) as f64).sqrt()
}

fn bead_angle(k: usize, n: usize) -> f64 {
    PI * (k as f64 + 0.5) / n as f64
}

/// Weights of `n` beads in the value of their cosine series at `angle`.
pub(crate) fn cosine_weights(angle: f64, n: usize) -> Vec<f64> {
    barycentric(
        angle,
        (0..n).map(|k| {
            (
                bead_angle(k, n),
                rgsafemath_core::sin_certified(bead_angle(k, n)),
            )
        }),
    )
}

/// Weights at `angle` of the cosine series through `nodes`, each an angle with the
/// size of its barycentric weight. The signs alternate (Berrut and Trefethen,
/// doi:10.1137/S0036144502417715).
fn barycentric(angle: f64, nodes: impl Iterator<Item = (f64, f64)> + Clone) -> Vec<f64> {
    // `cos node − cos angle` without cancellation.
    let gap = |node: f64| {
        2.0 * rgsafemath_core::sin_certified(0.5 * (angle + node))
            * rgsafemath_core::sin_certified(0.5 * (angle - node))
    };
    if let Some(hit) = nodes.clone().position(|(node, _)| gap(node) == 0.0) {
        return nodes
            .enumerate()
            .map(|(m, _)| if m == hit { 1.0 } else { 0.0 })
            .collect();
    }
    let mut out: Vec<f64> = nodes
        .enumerate()
        .map(|(m, (node, size))| if m % 2 == 0 { size } else { -size } / gap(node))
        .collect();
    let total: f64 = out.iter().sum();
    out.iter_mut().for_each(|w| *w /= total);
    out
}

fn weighted(weights: &[f64], values: &[&[f64]]) -> Vec<f64> {
    let mut out = vec![0.0; values[0].len()];
    for (weight, values) in weights.iter().zip(values) {
        (out.iter_mut().zip(*values)).for_each(|(o, v)| *o += weight * v);
    }
    out
}

fn length(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn transposed(a: &[f64], rows: usize, columns: usize) -> Vec<f64> {
    (0..columns)
        .flat_map(|c| (0..rows).map(move |r| a[r * columns + c]))
        .collect()
}

fn columns(a: &[f64], rows: usize) -> Vec<Vec<f64>> {
    let count = a.len() / rows;
    (0..count)
        .map(|c| a.iter().skip(c).step_by(count).copied().collect())
        .collect()
}

/// The vectors and then the sum of every two, as [`pair`] counts them.
fn sums_of_pairs(vectors: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut out = vectors.to_vec();
    for (s, a) in vectors.iter().enumerate() {
        for b in &vectors[..s] {
            out.push(a.iter().zip(b).map(|(a, b)| a + b).collect());
        }
    }
    out
}

/// Place of the sum of the vectors `s` and `t` of `m`.
fn pair(m: usize, s: usize, t: usize) -> usize {
    let (s, t) = (s.max(t), s.min(t));
    m + s * (s - 1) / 2 + t
}

/// Whether the surface has third and fourth derivatives of its own.
fn gives_jets<P: Pes>(surface: &mut P, x: &[f64]) -> bool {
    let mut along = vec![0.0; x.len()];
    along[0] = 1.0;
    surface.has_directional_second_derivative()
        && (surface.directional(x, &along))
            .is_ok_and(|jet| jet.cubic.len() == x.len() && jet.quartic.len() == x.len())
}

/// `t` with each index turned from the columns of `whole` to its rows.
fn turned(t: &[f64], whole: &[f64], d: usize) -> Vec<f64> {
    let mut out = t.to_vec();
    for _ in 0..3 {
        // Each pass turns the first index and puts it last.
        let mut next = vec![0.0; d * d * d];
        for (first, slab) in out.chunks_exact(d * d).enumerate() {
            for (cell, value) in next.chunks_exact_mut(d).zip(slab) {
                for (i, o) in cell.iter_mut().enumerate() {
                    *o += value * whole[i * d + first];
                }
            }
        }
        out = next;
    }
    out
}

/// `Σ_m weights[row m] values[m]` for every row.
pub(crate) fn blend(weights: &[f64], values: &[&[f64]]) -> Vec<Vec<f64>> {
    (weights.chunks_exact(values.len()))
        .map(|row| {
            let mut out = vec![0.0; values[0].len()];
            for (w, value) in row.iter().zip(values) {
                out.iter_mut().zip(*value).for_each(|(o, v)| *o += w * v);
            }
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ExternalMotion;

    #[test]
    fn a_short_cosine_series_is_carried_between_times_and_beads() {
        let series = |angle: f64| 0.7 - 1.3 * angle.cos() + 0.4 * (6.0 * angle).cos();
        for (n, steps) in [(8, 8), (16, 8), (32, 64)] {
            let ring: Vec<f64> = (0..n).map(|k| series(bead_angle(k, n))).collect();
            for m in 0..=steps {
                let angle = PI * m as f64 / steps as f64;
                let found = dot(&cosine_weights(angle, n), &ring);
                assert!((found - series(angle)).abs() < 1e-13, "{n} {angle} {found}");
            }
            let motions = [];
            let mut along = PathDerivatives::through(ring.clone(), vec![1.0], &motions);
            while along.steps < steps {
                assert!(along.refine());
            }
            let values: Vec<f64> = along.times.iter().map(|time| time.y[0]).collect();
            let weights = along.to_beads(&BeadTimes::uniform(n)).unwrap();
            for (row, value) in weights.chunks_exact(steps + 1).zip(&ring) {
                assert!((dot(row, &values) - value).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn a_bent_molecule_that_gets_straight_on_its_path_is_refused() {
        let masses: Vec<f64> = [2.0, 1.0, 2.0].map(|m: f64| [1822.9 * m; 3]).concat();
        let root: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
        let shape = |aside: f64| vec![-1.9, 0.0, 0.0, 0.1, aside, 0.0, 1.8, 0.0, 0.0];
        let motions = |linear| {
            let at = if linear { shape(0.0) } else { shape(0.4) };
            crate::anharmonic::generators(&at, &masses, ExternalMotion::Molecule { linear })
                .expect("the motions")
        };
        // The middle atom crosses to `closest` at a quarter of the period.
        let refused = |closest: f64, motions: &[Generator]| {
            let beads: Vec<f64> = (0..8)
                .flat_map(|k| {
                    let x = shape(closest + 0.4 * bead_angle(k, 8).cos());
                    x.into_iter()
                        .zip(&root)
                        .map(|(x, r)| x * r)
                        .collect::<Vec<_>>()
                })
                .collect();
            let path = PathDerivatives::through(beads, root.clone(), motions);
            let own = linalg::eye(root.len());
            (path.times.iter()).find_map(|time| path.frame(&time.y, &own).err())
        };
        let bent = motions(false);
        let reason = refused(5.0e-5, &bent).expect("a refusal").to_string();
        assert!(reason.contains("1e-4 bohr of one line"), "{reason}");
        assert!(refused(5.0e-4, &bent).is_none());
        assert!(refused(5.0e-5, &motions(true)).is_none());
    }
}
