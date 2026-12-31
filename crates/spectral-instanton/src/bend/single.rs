//! What the softest direction across the orbit changes in `ln κ` when its motion is
//! not harmonic.
//!
//! The rate of an orbit has every fluctuation Gaussian. Where a direction across the
//! path is soft or has a steep wall, the action along it is no parabola where the ring
//! moves. The stiffness alone does not show that, so every direction is looked at.
//! The rings are held at places along that direction with every other motion relaxed,
//! as for a bend, and give three things: the action, the determinant of the other
//! motions and the shape of the direction along the path.
//!
//! These make the potential of one particle that moves in imaginary time. At bead `j`
//! the direction has the amplitude `a_j`, and its own equation gives the curvature
//! `k_j = λ + (a_{j+1} - 2a_j + a_{j-1})/(h² a_j)` that the particle feels there. The
//! anharmonic part of the action and the determinant of the other motions are the
//! same at every bead. The change is the logarithm of the trace of the ordered
//! product over that of the harmonic particle. It takes no call of the surface.
//!
//! The places are at distances along a straight line. Where the motion goes round a circle
//! the line ends after a quarter turn, so there is no integral for it.
//!
//! A pair of equal modes is a bend and has its own integral.

use super::{
    beads_for, beads_on, dot, is_pair, known_saddle, orthonormal, softest, system_motion,
    thrifty_ring, turns_freely, widen, widening, Bent, Side, Stop,
};
use crate::error::SiError;
use crate::family_inversion::Spline;
use crate::forcegate::WRONG_STATE;
use crate::held_action::{self, Slopes, MISFIT};
use crate::linalg;
use crate::pes::Pes;
use crate::spectral::{best_rotation, eckart_basis, ExternalMotion};
use crate::step_error::Orbit;
use crate::uniform_rate::crossover_beta_of;
use crate::ColdSystem;

use std::f64::consts::PI;

/// Change of `ln κ`, or part of it, above which the direction is integrated.
const LARGE: f64 = 0.25;
/// Harmonic action of the first place on either side.
const FIRST: f64 = 0.5;
/// Least curvature that this place is chosen with, over that of the saddle.
const LEAST: f64 = 0.1;
/// Fall of the logarithm of the integrand at the second place.
const SECOND: f64 = 2.5;
/// The least that it has to have fallen at the last place for the change to be known.
const LEAST_SECOND: f64 = 1.25;
/// Fall from one place of the integral to the next, and the most that is left so.
const STEP: f64 = 1.5;
const GAP: f64 = 2.5;
/// The most from the orbit to the first place, where the potential turns most.
const FIRST_GAP: f64 = 1.5;
/// Fall where the integral ends, and the least at which it may.
const END: f64 = 10.0;
const LEAST_END: f64 = 5.0;
/// The least that the action itself has risen there. Beside a steep wall the integrand
/// falls by its determinant while the particle still moves on beyond the place.
const RISE: f64 = 4.0;
/// Most places that are put between two of them at a time.
const MIDDLES: usize = 6;
/// Most places on one side.
const PLACES: usize = 14;
/// Most searches without a ring on one side.
const LOSSES: usize = 3;
/// Fall of the action behind a ridge that shows another orbit.
const RIDGE: f64 = 0.05;
/// Step, over the one before it, from which a place in its middle has to agree with the
/// curve between its ends, and the most that the action there may differ from it. A
/// longer step can pass over a whole valley. From the first place to the second it is
/// 1.24 for a harmonic motion.
const WIDE: f64 = 1.3;
const AGREES: f64 = 0.25;
/// Curvature of the action over the last step, over the one from the orbit to the first
/// place, below which the action can be on its way to the top of a ridge.
const BENDS_OVER: f64 = 0.25;
/// Fewest beads. With 12 the change was off by up to 0.13 on the models.
const BEADS: usize = 16;
/// The smaller ring, whose change shows the error of the number of beads.
const COARSE: f64 = 0.75;
/// Hessians of the whole ring that an integral may take.
const HESSIANS: usize = 400;
/// Share of the motion of two modes in one direction above which they are the same
/// direction, once without and once with a node along the path.
const SAME: f64 = 0.7;
/// Eigenvalue of the next direction over that of the softest one below which it is looked
/// at too where the softest one needs an integral. Where it needs none the next one is
/// looked at whatever its stiffness, because nothing else sees a wall there.
pub(crate) const CLOSE: f64 = 2.0;
/// Parts of the way from one place to the next in the potential of the particle.
const PARTS: usize = 6;
/// Angle from the direction by which the way of the ring may turn. The distance along the
/// direction grows with the way up to a quarter turn and has its largest value there.
const TURN: f64 = 75.0 * PI / 180.0;
/// Points of the grid that the particle moves on.
const GRID: usize = 121;
/// Fall of the logarithm of the lowest wave at the end of the grid.
const DECAY: f64 = 10.0;
/// Times that the step of the particle over one bead is halved. With one step a bead the
/// change was off by up to 1.3 under a wall of 1 hartree/bohr⁴.
const HALVINGS: usize = 3;

/// The softest direction and what it changes.
#[derive(Clone, Debug)]
pub(crate) struct Along {
    /// Eigenvalue over that of the softest vibration of the saddle.
    pub ratio: f64,
    /// The same for the next motion that goes across the path in another direction.
    /// `None` where none of the softest modes is one.
    pub second: Option<f64>,
    /// `β/β_c`.
    pub over: f64,
    /// Change of `ln κ`, also where it is only an estimate.
    pub shift: Option<Change>,
    /// Numerical error of `shift` where it is integrated.
    pub error: Option<f64>,
    /// What a jump of the energy along the direction adds to the bar of the row. That bar
    /// has the jump between the saddle and the orbit.
    pub energies: f64,
    pub integrated: bool,
    /// Why there is no integral although the direction needs one.
    pub refusal: Option<String>,
    /// Another orbit lies behind a ridge beside this one. The change does not have it.
    pub ridge: bool,
    /// The motion turns like an internal rotation, so `shift` is only the largest change
    /// that the rest of the full turn can make.
    pub turns: bool,
    /// The directions beside the one of `shift` that were looked at.
    pub beside: Option<Beside>,
    /// `shift` belongs to the direction of `second` and [`Self::beside`] to the softer ones.
    pub of_next: bool,
    /// Gradient at the saddle of the coordinate that the integral is over, Cartesian.
    pub gradient: Option<Vec<f64>>,
}

/// Mean over the beads.
fn mean_bead(ring: &[f64], d: usize) -> Vec<f64> {
    let share = d as f64 / ring.len() as f64;
    (0..d)
        .map(|i| share * ring.iter().skip(i).step_by(d).sum::<f64>())
        .collect()
}

/// What the places say of the directions beside the one of [`Along`], together.
#[derive(Clone, Debug)]
pub(crate) struct Beside {
    pub count: usize,
    /// Change of `ln κ` by all of them.
    pub shift: Option<f64>,
    /// Sum of the sizes of their changes.
    pub size: Option<f64>,
    /// Why the look at the last one did not end.
    pub refusal: Option<String>,
    /// Sum of their [`Along::energies`]. Zero without `size`.
    pub energies: f64,
    pub ridge: bool,
    pub turns: bool,
    /// Both directions need an integral, and there is one for a single direction.
    pub both: bool,
}

impl Along {
    fn needs_integral(&self) -> bool {
        self.integrated || self.shift.is_some_and(Change::is_large)
    }

    /// Whether the places leave nothing open that the ones along another direction could add to.
    fn is_known(&self) -> bool {
        self.shift.is_some() && !self.ridge
    }
}

impl Beside {
    /// `None` without a direction.
    fn of(looked: &[Along], both: bool) -> Option<Self> {
        let sum = |part: fn(Change) -> f64| -> Option<f64> {
            looked.iter().map(|one| one.shift.map(part)).sum()
        };
        let size = sum(Change::size);
        let energies = looked.iter().map(|one| one.energies).sum();
        (!looked.is_empty()).then(|| Self {
            count: looked.len(),
            shift: sum(|shift| shift.whole),
            size,
            energies: size.map_or(0.0, |_| energies),
            refusal: looked.iter().find_map(|one| one.refusal.clone()),
            ridge: looked.iter().any(|one| one.ridge),
            turns: looked.iter().any(|one| one.turns),
            both,
        })
    }
}

/// What is taken of the softest direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Look {
    Ratio,
    /// Also places along it, and the integral where that is needed.
    Places,
}

/// Whose orbit it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Own {
    Rated,
    /// Its own rate was refused. More than one motion can be unstable there.
    Refused,
}

/// What the direction changes in `ln κ`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Change {
    pub whole: f64,
    /// Part of the action. The determinant of the other motions has the rest.
    pub action: f64,
    /// Distance from the change with the determinant spread over the beads by the
    /// second moment of the direction in place of the fourth.
    pub spread: f64,
}

impl Change {
    /// The two parts can cancel, and their errors do not.
    pub(crate) fn size(self) -> f64 {
        self.action.abs() + (self.whole - self.action).abs()
    }

    fn is_large(self) -> bool {
        let rest = (self.whole - self.action).abs();
        self.whole.abs().max(self.action.abs()).max(rest) > LARGE
    }
}

/// The ring at one place, less the one at the orbit.
#[derive(Clone)]
struct Place {
    /// Distance from the orbit, and with its sign.
    r: f64,
    z: f64,
    action: f64,
    prefactor: f64,
    /// Derivative of the action along `r`.
    slope: f64,
    moved: Vec<f64>,
    /// The step to it was wide, and no place in between has agreed with the curve yet.
    open: bool,
}

impl Place {
    fn orbit() -> Self {
        Self {
            r: 0.0,
            z: 0.0,
            action: 0.0,
            prefactor: 0.0,
            slope: 0.0,
            moved: Vec::new(),
            open: false,
        }
    }

    fn fall(&self) -> f64 {
        self.action - self.prefactor
    }

    /// How far the way has turned from the direction, and the radius of its circle. A way
    /// to one side that is a chord of `moved` has gone `r` along the direction.
    fn turn(&self) -> (f64, f64) {
        let chord = dot(&self.moved, &self.moved).sqrt();
        if chord <= self.r {
            return (0.0, f64::INFINITY);
        }
        let half = (self.r / chord).acos();
        (2.0 * half, chord / (2.0 * half.sin()))
    }

    /// Growth of the prefactor over what a turn on a circle gives it. The ring is free along
    /// the circle, and the part of that across the direction has no curvature after a quarter
    /// turn. A valley that bends as much has nothing of this.
    fn growth_of_a_turn(&self) -> f64 {
        self.prefactor / -self.turn().0.cos().abs().ln()
    }

    /// Whether the way has turned by `least` on a circle.
    fn is_turned(&self, least: f64) -> bool {
        self.turn().0 > least && self.growth_of_a_turn() > 0.1
    }

    /// Where a way on this circle has turned by [`TURN`].
    fn end_of_turn(&self) -> f64 {
        self.turn().1 * TURN.sin()
    }

    /// Whether the particle gets no further.
    fn is_end(&self) -> bool {
        self.fall() >= END && self.action >= RISE
    }

    fn slope_of_z(&self) -> f64 {
        if self.z < 0.0 {
            -self.slope
        } else {
            self.slope
        }
    }
}

/// The cubic with these values and slopes at the ends of a step, at the part `t` of it.
pub(crate) fn cubic(from: (f64, f64), to: (f64, f64), wide: f64, t: f64) -> f64 {
    let rest = 1.0 - t;
    let ends = from.0 * (1.0 + 2.0 * t) * rest * rest + to.0 * (3.0 - 2.0 * t) * t * t;
    ends + wide * (from.1 * t * rest * rest - to.1 * t * t * rest)
}

/// The places with more of them in between. The slopes are known for the action, and a
/// spline without them is off by more where the action bends up steeply.
fn between(places: &[&Place]) -> Result<Vec<Place>, SiError> {
    let at = places.iter().map(|place| place.z).collect();
    let others = Spline::new(at, places.iter().map(|place| place.prefactor).collect())?;
    let mut out = vec![places[0].clone()];
    for pair in places.windows(2) {
        let wide = pair[1].z - pair[0].z;
        for i in 1..PARTS {
            let t = i as f64 / PARTS as f64;
            let z = pair[0].z + t * wide;
            let [from, to] = [0, 1].map(|i| (pair[i].action, pair[i].slope_of_z()));
            out.push(Place {
                r: z.abs(),
                z,
                action: cubic(from, to, wide, t),
                prefactor: others.eval(z).0,
                ..Place::orbit()
            });
        }
        out.push(pair[1].clone());
    }
    Ok(out)
}

/// The places, in the order of `z` and with the orbit among them, where each action is the
/// one that the slopes give.
fn by_slopes(places: &[&Place]) -> Result<Vec<Place>, SiError> {
    let held = places.iter().map(|place| held_action::Place {
        at: place.z,
        action: place.action,
        slope: place.slope_of_z(),
    });
    let slopes = Slopes::new(held.collect(), &[])?;
    let orbit = slopes.work(0.0);
    Ok((places.iter())
        .map(|place| Place {
            action: slopes.work(place.z) - orbit,
            ..(*place).clone()
        })
        .collect())
}

/// The change where every bead moves by the same share of the direction: the integral
/// over the places, over that with the harmonic action. It leaves out that the
/// motion is quantized along the path, so it says how large the change is and no more.
fn of_places(places: &[&Place], curvature: f64) -> Result<Option<Change>, SiError> {
    if places.len() < 4 {
        return Ok(None);
    }
    let places = between(places)?;
    let sum = |fall: &dyn Fn(&Place) -> f64| -> f64 {
        let ends = places.windows(2).map(|pair| {
            0.5 * (pair[1].z - pair[0].z) * ((-fall(&pair[0])).exp() + (-fall(&pair[1])).exp())
        });
        ends.sum::<f64>().ln()
    };
    let harmonic = sum(&|place| 0.5 * curvature * place.z.powi(2));
    let found = Change {
        whole: sum(&|place| place.fall()) - harmonic,
        action: sum(&|place| place.action) - harmonic,
        spread: 0.0,
    };
    Ok((found.whole.is_finite() && found.action.is_finite()).then_some(found))
}

/// The direction on half the ring, for the particle in imaginary time.
struct Shape {
    step: f64,
    eigenvalue: f64,
    amplitude: Vec<f64>,
}

impl Shape {
    /// `None` where the direction turns back along the path, so that one
    /// coordinate does not hold it.
    fn new(step: f64, eigenvalue: f64, direction: &[f64], d: usize) -> Option<Self> {
        let sizes = direction.chunks_exact(d).map(|bead| dot(bead, bead).sqrt());
        let sizes: Vec<f64> = sizes.collect();
        let largest = (0..sizes.len()).max_by(|&a, &b| sizes[a].total_cmp(&sizes[b]))?;
        let there = &direction[largest * d..(largest + 1) * d];
        let amplitude: Vec<f64> = (direction.chunks_exact(d).zip(&sizes))
            .map(|(bead, size)| size * dot(bead, there).signum())
            .collect();
        (amplitude.iter().all(|a| *a > 0.02 * sizes[largest])).then_some(Self {
            step,
            eigenvalue,
            amplitude,
        })
    }

    /// Curvature that the particle feels at each bead.
    fn curvatures(&self) -> Vec<f64> {
        let a = &self.amplitude;
        (0..a.len())
            .map(|j| {
                let (before, after) = (a[j.saturating_sub(1)], a[(j + 1).min(a.len() - 1)]);
                self.eigenvalue + (after - 2.0 * a[j] + before) / (self.step.powi(2) * a[j])
            })
            .collect()
    }

    /// Eigenvalues and vectors of the full ring with these curvatures on one half.
    fn ring(curvatures: &[f64], step: f64) -> Result<(Vec<f64>, Vec<f64>), SiError> {
        let n = curvatures.len();
        let beads = 2 * n;
        let mut matrix = vec![0.0; beads * beads];
        for i in 0..beads {
            let k = curvatures[i.min(beads - 1 - i)];
            matrix[i * beads + i] = 2.0 + step.powi(2) * k;
            let next = (i + 1) % beads;
            matrix[i * beads + next] = -1.0;
            matrix[next * beads + i] = -1.0;
        }
        linalg::eigh(&matrix, beads)
    }

    /// `½ ln|det A| + ½ ln|wᵀA⁻¹w|` of the ring with `curvatures` and the direction
    /// `w`: what the determinant with the direction held has of the particle itself.
    fn held(&self, curvatures: &[f64]) -> Result<Option<f64>, SiError> {
        let (values, vectors) = Self::ring(curvatures, self.step)?;
        let beads = values.len();
        let (mut logarithm, mut sign, mut inverse) = (0.0, 1.0, 0.0);
        for (k, value) in values.iter().enumerate() {
            let along: f64 = (0..beads)
                .map(|i| self.amplitude[i.min(beads - 1 - i)] * vectors[i * beads + k])
                .sum();
            logarithm += value.abs().ln();
            sign *= value.signum();
            inverse += 0.5 * along * along / value;
        }
        let known = sign * inverse > 0.0 && logarithm.is_finite();
        Ok(known.then(|| 0.5 * (logarithm + inverse.abs().ln())))
    }

    /// Change of `ln κ` when the particle has the potential of `places`, which are
    /// in the order of `z` and have the orbit among them. `None` where they do not
    /// give one. With `whole` the integrand has to fall far enough on both sides.
    fn change(&self, places: &[&Place], whole: bool) -> Result<Option<Change>, SiError> {
        if places.len() < 4 {
            return Ok(None);
        }
        // The curvature comes from the slopes, because that of a spline through the
        // action swings from one place to the next.
        let slopes = places.iter().map(|place| place.slope_of_z()).collect();
        let slopes = Spline::new(places.iter().map(|place| place.z).collect(), slopes)?;
        let places = between(places)?;
        let n = self.amplitude.len();
        let beta = 2.0 * n as f64 * self.step;
        let moment = |power: i32| {
            let sum: f64 = self.amplitude.iter().map(|a| a.powi(power)).sum();
            (sum / n as f64).powf(1.0 / f64::from(power))
        };
        let at: Vec<f64> = places.iter().map(|place| place.z * moment(4)).collect();
        let near: Vec<f64> = places.iter().map(|place| place.z * moment(2)).collect();
        let excess: Vec<f64> = (places.iter())
            .map(|place| (place.action - self.step * self.eigenvalue * place.z.powi(2)) / beta)
            .collect();
        let wide = moment(4);
        // Slope and curvature of `excess` by its own coordinate.
        let bends = |x: f64| {
            let z = x / wide;
            let (slope, curvature, _) = slopes.eval(z);
            let harmonic = 2.0 * self.step * self.eigenvalue;
            let unit = beta * wide;
            (
                (slope - harmonic * z) / unit,
                (curvature - harmonic) / (unit * wide),
            )
        };
        let curvatures = self.curvatures();
        let felt = |z: f64| -> Vec<f64> {
            (curvatures.iter().zip(&self.amplitude))
                .map(|(k, a)| k + if z == 0.0 { 0.0 } else { bends(z * a).1 })
                .collect()
        };
        let Some(own) = self.held(&curvatures)? else {
            return Ok(None);
        };
        let mut others = Vec::with_capacity(places.len());
        for place in &places {
            others.push(match (place.z == 0.0, self.held(&felt(place.z))?) {
                (true, _) => Some(0.0),
                (false, held) => held.map(|held| -(place.prefactor + held - own) / beta),
            });
        }
        let Some(centre) = places.iter().position(|place| place.z == 0.0) else {
            return Ok(None);
        };
        // The determinant of the other motions has no meaning beyond a place where it
        // changes its sign, and next to one it grows without a limit.
        let open = |i: usize, inner: usize| match (others[i], others[inner]) {
            (Some(out), Some(inner)) => beta * (out - inner) >= -1.0,
            _ => false,
        };
        let first = (0..centre)
            .rev()
            .take_while(|&i| others[i].is_some())
            .last();
        let last = (centre + 1..places.len())
            .take_while(|&i| others[i].is_some())
            .last();
        let (mut first, mut last) = (first.unwrap_or(centre), last.unwrap_or(centre));
        while last > centre && !open(last, last - 1) {
            last -= 1;
        }
        while first < centre && !open(first, first + 1) {
            first += 1;
        }
        let ends = places[first].fall().min(places[last].fall());
        if last - first < 3 || (whole && ends < LEAST_END) {
            return Ok(None);
        }
        let kept = first..=last;
        let rest: Vec<f64> = kept.clone().map(|i| others[i].unwrap_or(0.0)).collect();
        let mut bare = Potential::new(at[kept.clone()].to_vec(), excess[kept.clone()].to_vec())?;
        for (end, x) in bare.beyond.iter_mut().zip([at[first], at[last]]) {
            *end = bends(x);
        }
        let beside = Potential::new(at[kept.clone()].to_vec(), rest.clone())?;
        let rest = Potential::new(near[kept].to_vec(), rest)?;
        let parts = 1 << HALVINGS;
        let fine: Vec<f64> = (curvatures.iter())
            .flat_map(|k| std::iter::repeat_n(*k, parts))
            .collect();
        let (harmonic, _) = Self::ring(&fine, self.step / parts as f64)?;
        if harmonic.iter().any(|value| !(*value > 0.0)) {
            return Ok(None);
        }
        let harmonic = 0.5 * harmonic.iter().map(|value| value.ln()).sum::<f64>();
        let change = |parts: &[&Potential]| -> Result<f64, SiError> {
            Ok(self.trace(&curvatures, parts, beta)? + harmonic)
        };
        let whole = change(&[&bare, &beside])?;
        let found = Change {
            whole,
            action: change(&[&bare])?,
            spread: (change(&[&bare, &rest])? - whole).abs(),
        };
        let finite = [found.whole, found.action, found.spread]
            .iter()
            .all(|v| v.is_finite());
        Ok(finite.then_some(found))
    }

    /// Logarithm of the trace of `∏ e^{-hv/2} e^{-hK} e^{-hv/2}` over the whole period.
    fn trace(
        &self,
        curvatures: &[f64],
        potential: &[&Potential],
        beta: f64,
    ) -> Result<f64, SiError> {
        let stiffest = curvatures.iter().fold(0.0_f64, |most, k| most.max(k.abs()));
        let softest = curvatures.iter().copied().fold(f64::INFINITY, f64::min);
        let range = potential
            .iter()
            .fold(0.0_f64, |most, part| most.max(part.widest()));
        let potential = |x: f64| potential.iter().map(|part| part.at(x)).sum::<f64>();
        let top = 30.0 / beta + 3.0 * stiffest.sqrt();
        let height = |x: f64| 0.5 * softest * x * x + potential(x).min(potential(-x));
        // Under a steep wall the potential is high long before the wave has died out. One that
        // leads down has no such place, and going on would only make the grid coarser.
        let (mut end, mut decay, mut last) = (0.0, 0.0, f64::INFINITY);
        for i in 1..=2000 {
            end = 0.1 * f64::from(i) * range;
            let here = height(end);
            decay += 0.1 * range * (2.0 * here.max(0.0)).sqrt();
            let falls = i >= 60 && here < 0.0 && here < last;
            if falls || (i >= 10 && here >= top && decay >= DECAY) {
                break;
            }
            last = here;
        }
        let step = self.step / f64::from(1 << HALVINGS);
        let spacing = 2.0 * end / (GRID - 1) as f64;
        let grid: Vec<f64> = (0..GRID).map(|i| -end + spacing * i as f64).collect();
        let mut kinetic = vec![0.0; GRID * GRID];
        for i in 0..GRID {
            for j in 0..GRID {
                let apart = i.abs_diff(j);
                let sign = if apart % 2 == 0 { 1.0 } else { -1.0 };
                kinetic[i * GRID + j] = match apart {
                    0 => PI * PI / 6.0,
                    _ => sign / (apart as f64).powi(2),
                } / spacing.powi(2);
            }
        }
        let (values, vectors) = linalg::eigh(&kinetic, GRID)?;
        let mut free = vec![0.0; GRID * GRID];
        for i in 0..GRID {
            for (k, value) in values.iter().enumerate() {
                let left = vectors[i * GRID + k] * (-step * value).exp();
                for j in 0..GRID {
                    free[i * GRID + j] += left * vectors[j * GRID + k];
                }
            }
        }
        let bent: Vec<f64> = grid.iter().map(|x| potential(*x)).collect();
        // The second half of the period is the first one backwards, so the trace is the
        // sum of the squares of the first.
        let mut half: Vec<f64> = (0..GRID * GRID)
            .map(|i| if i % (GRID + 1) == 0 { 1.0 } else { 0.0 })
            .collect();
        let mut logarithm = 0.0;
        for k in curvatures {
            let weight: Vec<f64> = (grid.iter().zip(&bent))
                .map(|(x, bent)| (-0.5 * step * (0.5 * k * x * x + bent)).exp())
                .collect();
            let mut bead: Vec<f64> = (free.iter().enumerate())
                .map(|(at, free)| weight[at / GRID] * free * weight[at % GRID])
                .collect();
            for _ in 0..HALVINGS {
                bead = product(&bead, &bead);
            }
            let mut next = product(&half, &bead);
            let largest = next.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
            next.iter_mut().for_each(|v| *v /= largest);
            logarithm += largest.ln();
            half = next;
        }
        Ok(2.0 * logarithm + dot(&half, &half).ln())
    }
}

/// Product of two matrices on the grid of the particle.
fn product(left: &[f64], right: &[f64]) -> Vec<f64> {
    let mut product = vec![0.0; GRID * GRID];
    for (row, out) in left.chunks_exact(GRID).zip(product.chunks_exact_mut(GRID)) {
        for (value, right) in row.iter().zip(right.chunks_exact(GRID)) {
            for (out, right) in out.iter_mut().zip(right) {
                *out += value * right;
            }
        }
    }
    product
}

/// A part of the potential between the places, which goes on beyond the last ones with
/// their slope and curvature as far as these lead up. The parts of the action and of
/// the determinant do so on their own: a determinant that comes near a change of its
/// sign leads down without a limit, and only the action holds the particle there.
struct Potential {
    inside: Spline,
    ends: [f64; 2],
    /// Slope and curvature there.
    beyond: [(f64, f64); 2],
}

impl Potential {
    fn new(at: Vec<f64>, value: Vec<f64>) -> Result<Self, SiError> {
        let ends = [at[0], at[at.len() - 1]];
        let inside = Spline::new(at, value)?;
        let beyond = ends.map(|end| {
            let (_, slope, curvature) = inside.eval(end);
            (slope, curvature)
        });
        Ok(Self {
            inside,
            ends,
            beyond,
        })
    }

    fn widest(&self) -> f64 {
        self.ends[1].max(-self.ends[0])
    }

    fn at(&self, x: f64) -> f64 {
        let end = x.clamp(self.ends[0], self.ends[1]);
        let value = self.inside.eval(end).0;
        let beyond = x - end;
        let (slope, curvature) = self.beyond[usize::from(beyond > 0.0)];
        value + (slope * beyond).max(0.0) + 0.5 * curvature.max(0.0) * beyond * beyond
    }
}

/// One way along the direction, with the places on it.
struct Way {
    side: Side,
    /// As it was at the place before the last one.
    before: Side,
    places: Vec<Place>,
    /// Searches that found no ring.
    losses: usize,
    /// Why it does not go on.
    end: Option<Halt>,
}

enum Halt {
    /// The integrand has fallen far enough.
    Done,
    /// The action goes over a ridge, behind which another orbit lies.
    Ridge,
    /// The way has turned by [`TURN`], as in an internal rotation.
    Turned,
    Lost(String),
}

impl Way {
    fn last(&self) -> (f64, f64) {
        self.places
            .last()
            .map_or((0.0, 0.0), |place| (place.r, place.fall()))
    }

    /// How far the next place is where the integrand falls by `fall` more.
    fn next(&self, fall: f64) -> f64 {
        let Some(last) = self.places.last() else {
            return 0.0;
        };
        let (r, before, prefactor) = match self.places.len() {
            1 => (0.0, 0.0, 0.0),
            n => {
                let place = &self.places[n - 2];
                (place.r, place.fall(), place.prefactor)
            }
        };
        let wide = last.r - r;
        let slope = last.slope - (last.prefactor - prefactor) / wide;
        let bend = (before - last.fall() + slope * wide) / (wide * wide);
        let step = if bend > 0.0 {
            2.0 * fall / (slope + (slope * slope + 4.0 * bend * fall).sqrt())
        } else if slope > 0.0 {
            fall / slope
        } else {
            wide
        };
        let next = last.r + step.clamp(0.2 * wide, 2.0 * wide);
        let on_circle = (0.7..1.3).contains(&last.growth_of_a_turn());
        if on_circle && (0.3 * TURN..0.95 * TURN).contains(&last.turn().0) {
            next.min(last.end_of_turn())
        } else {
            next
        }
    }

    /// How many places lead up to the top of a ridge, where the action falls behind one.
    fn up_to_the_ridge(&self) -> Option<usize> {
        let (mut top, mut count) = (0.0, 0);
        for (i, place) in self.places.iter().enumerate() {
            if place.action > top {
                (top, count) = (place.action, i + 1);
            } else if top - place.action > RIDGE {
                return Some(count);
            }
        }
        None
    }

    fn step_before(&self, i: usize) -> f64 {
        self.places[i].r - i.checked_sub(1).map_or(0.0, |i| self.places[i].r)
    }

    /// Action on the curve from the place before `i` to it.
    fn curve(&self, i: usize, t: f64) -> f64 {
        let from = i.checked_sub(1).map_or((0.0, 0.0), |i| {
            (self.places[i].action, self.places[i].slope)
        });
        let to = (self.places[i].action, self.places[i].slope);
        cubic(from, to, self.step_before(i), t)
    }

    /// Whether the action from the place before `i` to it is still a guess: over a wide
    /// step, and where the slopes at its ends make the curve fall as behind a ridge.
    fn is_open(&self, i: usize) -> bool {
        let mut top = (self.places[..i].iter()).fold(0.0_f64, |top, place| top.max(place.action));
        self.places[i].open
            || (1..PARTS).any(|part| {
                let action = self.curve(i, part as f64 / PARTS as f64);
                top = top.max(action);
                top - action > RIDGE
            })
    }

    /// Whether the integrand is lower at the last place than at the orbit. Else what lies
    /// behind it can be as large as all that is known.
    fn has_fallen(&self) -> bool {
        self.last().1 >= LEAST_SECOND
    }

    /// Whether the slope of the action comes to its largest value, as before a ridge.
    fn bends_over(&self) -> bool {
        let [.., before, last] = self.places.as_slice() else {
            return true;
        };
        let first = &self.places[0];
        let curvature = (last.slope - before.slope) / (last.r - before.r);
        curvature < BENDS_OVER * first.slope / first.r
    }

    /// Whether nothing speaks for another orbit between the places or behind the last one.
    fn is_known(&self) -> bool {
        let far = self.last().1 >= LEAST_END;
        self.has_fallen() && !self.has_open() && (far || !self.bends_over())
    }

    fn has_open(&self) -> bool {
        (0..self.places.len()).any(|i| self.is_open(i))
    }

    /// Whether only the energies fall behind the ridge. The slopes then lead over none, so
    /// a jump of the energy looks like one.
    fn only_energies_fall(&self) -> Result<bool, SiError> {
        let orbit = Place::orbit();
        let places: Vec<&Place> = [&orbit].into_iter().chain(&self.places).collect();
        let mut top = 0.0_f64;
        Ok(by_slopes(&places)?.iter().all(|place| {
            top = top.max(place.action);
            top - place.action <= RIDGE
        }))
    }
}

/// The rings along the direction.
struct Valley<'r, 'p, P: Pes> {
    bent: Bent<'r, 'p, P>,
    ways: [Way; 2],
    shape: Option<Shape>,
}

impl<'r, 'p, P: Pes> Valley<'r, 'p, P> {
    fn new(bent: Bent<'r, 'p, P>, eigenvalue: f64) -> Self {
        let ways = [1.0, -1.0].map(|sign| {
            let side = bent.side([sign, 0.0]);
            Way {
                before: side.clone(),
                side,
                places: Vec::new(),
                losses: 0,
                end: None,
            }
        });
        let (step, d) = (bent.ring.step, bent.ring.d);
        Self {
            shape: Shape::new(step, eigenvalue, &bent.frame.plane, d),
            bent,
            ways,
        }
    }

    fn place(&mut self, side: &mut Side, r: f64, guess: Option<Vec<f64>>) -> Result<Place, Stop> {
        // A search that starts too far away can run off to where nothing is finite.
        let weight = match self.bent.reach(side, r, guess) {
            Err(Stop::Error(error @ (SiError::Runtime(_) | SiError::NonFinite { .. }))) => {
                return Err(Stop::Lost {
                    at: f64::NAN,
                    error,
                })
            }
            other => other?,
        };
        let centre = &self.bent.frame.centre;
        Ok(Place {
            r,
            z: side.direction[0] * r,
            action: weight.action - centre.action,
            prefactor: weight.log_prefactor - centre.log_prefactor,
            slope: side.held.slope,
            moved: self.bent.moved(side),
            open: false,
        })
    }

    /// Goes to `r` on one way, or part of the way there where a search finds no
    /// ring. It ends where that happens too often, because a ring that comes to its
    /// own end is lost at every step.
    fn go(&mut self, way: usize, r: f64, guess: Option<Vec<f64>>) -> Result<(), SiError> {
        let start = self.ways[way].side.clone();
        let (from, _) = self.ways[way].last();
        let (mut at, mut guess) = (r, guess);
        loop {
            let mut side = start.clone();
            match self.place(&mut side, at, guess.take()) {
                Ok(place) => {
                    let way = &mut self.ways[way];
                    if place.is_turned(1.02 * TURN) {
                        way.losses += 1;
                        at = place.end_of_turn().min(from + 0.9 * (at - from));
                        if way.losses > LOSSES || at < 1.02 * from {
                            way.end = Some(Halt::Turned);
                            return Ok(());
                        }
                        continue;
                    }
                    way.before = start;
                    way.side = side;
                    let turned = place.is_turned(0.95 * TURN);
                    way.places.push(place);
                    let last = way.places.len() - 1;
                    way.places[last].open =
                        last > 0 && way.step_before(last) > WIDE * way.step_before(last - 1);
                    if way.up_to_the_ridge().is_some() {
                        way.end = Some(Halt::Ridge);
                    } else if way.places[last].is_end() {
                        way.end = Some(Halt::Done);
                    } else if turned {
                        way.end = Some(Halt::Turned);
                    }
                    return Ok(());
                }
                Err(Stop::Error(error)) => return Err(error),
                Err(Stop::Lost { at: seen, error }) => {
                    let way = &mut self.ways[way];
                    way.losses += 1;
                    if way.losses > LOSSES {
                        way.end = Some(Halt::Lost(error.to_string()));
                        return Ok(());
                    }
                    let half = 0.5 * (at - from);
                    let seen = 0.9 * (seen - from);
                    at = from
                        + if seen < half && seen > 0.2 * half {
                            seen
                        } else {
                            half
                        };
                }
            }
        }
    }

    /// A second place on a way that turns before the first one is far.
    fn fill(&mut self, way: usize) -> Result<(), SiError> {
        let own = &self.ways[way];
        if let (Some(Halt::Turned), [only]) = (&own.end, own.places.as_slice()) {
            let (mut side, middle) = (own.before.clone(), 0.5 * only.r);
            match self.place(&mut side, middle, None) {
                Ok(place) => self.ways[way].places.insert(0, place),
                Err(Stop::Error(error)) => return Err(error),
                Err(Stop::Lost { .. }) => {}
            }
        }
        Ok(())
    }

    /// Places between two of them while the integrand falls too far from one to the
    /// next or the action between them is a guess. Those that are not needed behind the
    /// end only bend the potential.
    fn refine(&mut self, way: usize) -> Result<(), SiError> {
        let before = self.ways[way].before.clone();
        for _ in 0..MIDDLES {
            let places = &self.ways[way].places;
            let known = |r: f64, place: Option<&Place>| {
                place.map_or((r, 0.0), |place| (place.r, place.fall()))
            };
            let gap = (0..places.len()).find(|&i| {
                let before = known(0.0, i.checked_sub(1).map(|i| &places[i]));
                let most = if i == 0 { FIRST_GAP } else { GAP };
                places[i].fall() - before.1 > most || self.ways[way].is_open(i)
            });
            let Some(i) = gap else {
                break;
            };
            let from = known(0.0, i.checked_sub(1).map(|i| &places[i])).0;
            let middle = 0.5 * (from + places[i].r);
            match self.place(&mut before.clone(), middle, None) {
                Ok(mut place) => {
                    let own = &mut self.ways[way];
                    if place.is_turned(1.02 * TURN) {
                        // The places from here on have left the circle.
                        own.places.truncate(i);
                        own.side = before.clone();
                        own.end = None;
                        own.losses += 1;
                        let last = place.end_of_turn();
                        if own.losses > LOSSES || last <= 1.02 * from {
                            own.end = Some(Halt::Turned);
                        } else {
                            self.go(way, last, None)?;
                        }
                        continue;
                    }
                    let agrees = (place.action - own.curve(i, 0.5)).abs() <= AGREES;
                    place.open = own.places[i].open && !agrees;
                    own.places[i].open = place.open;
                    own.places.insert(i, place);
                    if own.up_to_the_ridge().is_some() {
                        own.end = Some(Halt::Ridge);
                        return Ok(());
                    }
                }
                Err(Stop::Error(error)) => return Err(error),
                Err(Stop::Lost { .. }) => break,
            }
        }
        let places = &mut self.ways[way].places;
        if let Some(end) = places.iter().position(Place::is_end) {
            places.truncate(end + 1);
        }
        Ok(())
    }

    /// The change from the places so far, up to the ridge where there is one. Every
    /// other place is left out with `few`.
    fn change(&self, whole: bool, few: bool) -> Result<Option<Change>, SiError> {
        let orbit = Place::orbit();
        self.change_of(&self.kept(&orbit, few), whole)
    }

    fn kept<'a>(&'a self, orbit: &'a Place, few: bool) -> Vec<&'a Place> {
        let mut places = vec![orbit];
        for way in &self.ways {
            let last = way.up_to_the_ridge().unwrap_or(way.places.len());
            let kept = way.places[..last].iter().enumerate();
            let kept = kept.filter(|(i, _)| !few || (last - 1 - i) % 2 == 0);
            places.extend(kept.map(|(_, place)| place));
        }
        places.sort_by(|a, b| a.z.total_cmp(&b.z));
        places
    }

    fn change_of(&self, places: &[&Place], whole: bool) -> Result<Option<Change>, SiError> {
        match &self.shape {
            // Past the top of a ridge the potential does not rise, so nothing would hold
            // the particle there.
            Some(shape) if !self.has_ridge() => shape.change(places, whole),
            // Without the shape of the direction there is no integral.
            _ if whole => Ok(None),
            _ => of_places(places, self.bent.curvature),
        }
    }

    /// The largest change that a direction which turns too far can have, from all `places`
    /// in the order of `z` and with the orbit among them. The part up to
    /// there is known. The rest of the full turn has at least nothing, and at most the
    /// integrand of the last place, as long as the action does not fall there. `None`
    /// where one side ends for another reason.
    fn change_of_a_turn(&self, places: &[&Place]) -> Result<Option<Change>, SiError> {
        let mut rest = 0.0;
        for (way, last) in self.ways.iter().zip([places.last(), places.first()]) {
            match (&way.end, last.filter(|_| !way.places.is_empty())) {
                (Some(Halt::Done), _) => {}
                (Some(Halt::Turned), Some(last)) => {
                    let (turn, radius) = last.turn();
                    rest += (-last.fall()).exp() * turn.cos() * (PI - turn) * radius;
                }
                _ => return Ok(None),
            }
        }
        if places.len() < 4 {
            return Ok(None);
        }
        let known: f64 = (between(places)?.windows(2))
            .map(|pair| {
                let ends = (-pair[0].fall()).exp() + (-pair[1].fall()).exp();
                0.5 * (pair[1].z - pair[0].z) * ends
            })
            .sum();
        let harmonic = (2.0 * PI / self.bent.curvature).sqrt();
        let ends = [known, known + rest].map(|integral| (integral / harmonic).ln());
        let farthest = if ends[0].abs() > ends[1].abs() {
            ends[0]
        } else {
            ends[1]
        };
        Ok(farthest.is_finite().then_some(Change {
            whole: farthest,
            action: farthest,
            spread: 0.0,
        }))
    }

    fn has_turned(&self) -> bool {
        (self.ways.iter())
            .any(|way| matches!(way.end, Some(Halt::Turned)) && way.last().1 < LEAST_END)
    }

    /// What the bar needs where `shift` is not the one that the slopes of the action give.
    fn energies(
        &self,
        (shift, turns): (Change, bool),
        beta: f64,
        from_saddle: f64,
    ) -> Result<f64, SiError> {
        let orbit = Place::orbit();
        let other = by_slopes(&self.kept(&orbit, false))?;
        let other: Vec<&Place> = other.iter().collect();
        let other = if turns {
            self.change_of_a_turn(&other)?
        } else {
            self.change_of(&other, false)?
        };
        let other = other.ok_or_else(|| {
            SiError::runtime("the slopes of the action along the direction give no change")
        })?;
        beside_the_orbit(shift.whole - other.whole, from_saddle, beta)
    }

    /// Whether every ridge is only a jump of the energy.
    fn jumps_down(&self) -> Result<bool, SiError> {
        for way in &self.ways {
            if matches!(way.end, Some(Halt::Ridge)) && !way.only_energies_fall()? {
                return Ok(false);
            }
        }
        Ok(self.has_ridge())
    }

    fn has_ridge(&self) -> bool {
        (self.ways.iter()).any(|way| matches!(way.end, Some(Halt::Ridge)))
    }

    fn has_open(&self) -> bool {
        self.ways.iter().any(Way::has_open)
    }

    fn refusal(&self) -> Option<String> {
        if self.has_ridge() {
            let reason = "the action goes over a ridge beside the orbit and falls again, so \
                          another orbit lies there";
            return Some(reason.to_string());
        }
        if self.has_open() {
            let reason = "the places beside the orbit do not settle the action between them, so \
                          another orbit can lie there";
            return Some(reason.to_string());
        }
        let short = |way: &Way| way.last().1 < LEAST_END;
        self.ways.iter().find_map(|way| match &way.end {
            Some(Halt::Lost(reason)) if short(way) => Some(format!(
                "the ring ends before the integrand has fallen far enough: {reason}"
            )),
            Some(Halt::Turned) if short(way) => Some(
                "the motion turns away from the direction, as in an internal rotation. \
                 [internal_rotation] integrates over a rotation where it is named"
                    .to_string(),
            ),
            _ => None,
        })
    }
}

/// Whether two modes move the beads in the same direction. The second can still have
/// a node along the path. Where one of them rests the other has no say.
fn is_same_direction(a: &[f64], b: &[f64], d: usize) -> bool {
    let (mut shared, mut all) = (0.0, 0.0);
    for (a, b) in a.chunks_exact(d).zip(b.chunks_exact(d)) {
        shared += dot(a, b).abs();
        all += (dot(a, a) * dot(b, b)).sqrt();
    }
    shared > SAME * all
}

/// Eigenvalue and mode of a direction across the path of a ring.
type Direction = (f64, Vec<f64>);

/// Lowest even mode of the ring `y` beside the motion through the barrier that is no
/// rigid motion, is not along the path and is no pair, and after it the next ones in other
/// directions, each with its eigenvalue. The ring can be unstable against the first. With
/// `needed` a ring without one is an error.
fn softest_across<P: Pes>(
    ring: &mut super::Ring<'_, P>,
    y: &[f64],
    needed: bool,
) -> Result<Option<Vec<Direction>>, SiError> {
    let rigid = orthonormal(&ring.generators(y), ring.rigid)?;
    let blocks = ring.blocks(y)?;
    let sector = ring.sector(&blocks, -1.0, &rigid, ring.rigid);
    let (values, vectors) = softest(&sector, &sector.factor()?)?;
    let velocity = ring.velocity(y);
    let takes = |(i, value): &(usize, &f64)| *i > 0 || **value > 0.0;
    let column = |i: usize| -> Vec<f64> {
        let entries = vectors.iter().skip(i).step_by(values.len());
        entries.copied().collect()
    };
    let is_across = |mode: &[f64]| {
        let along: f64 = (mode.chunks_exact(ring.d).zip(velocity.chunks_exact(ring.d)))
            .map(|(mode, v)| dot(mode, v).powi(2) / dot(v, v).max(f64::MIN_POSITIVE))
            .sum();
        along <= 0.5
    };
    let mut modes = (values.iter().enumerate().filter(takes))
        .map(|(i, value)| (i, *value, column(i)))
        .filter(|(_, _, mode)| is_across(mode));
    if let Some((i, value, mode)) = modes.next() {
        let pair = is_pair(&values, i) || (i > 0 && is_pair(&values, i - 1));
        let mut across = vec![(value, mode)];
        for (_, value, mode) in modes {
            if !(across.iter()).any(|(_, other)| is_same_direction(other, &mode, ring.d)) {
                across.push((value, mode));
            }
        }
        return Ok((!pair).then_some(across));
    }
    if needed {
        return Err(SiError::runtime(
            "none of the softest motions of the orbit goes across the path",
        ));
    }
    Ok(None)
}

/// What the softest direction across `orbit` changes in its `ln κ`.
///
/// Two places on each side show whether the change is large, and more places are
/// taken only then. `None` where the direction belongs to a pair of modes, where the
/// system has rigid motions of another kind than those of a nonlinear molecule, and
/// at or above the crossover. `from_saddle` is what the action of the orbit has of a jump
/// of the energy between the saddle and it.
pub(crate) fn along_softest<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    (orbit, from_saddle): (&Orbit, f64),
    saddle: &mut Option<Vec<f64>>,
    (own, look): (Own, Look),
) -> Result<Option<Along>, SiError> {
    let rigid = match system_motion(system)? {
        ExternalMotion::Molecule { linear: false } => super::RIGID,
        ExternalMotion::None => 0,
        _ => return Ok(None),
    };
    let modes = known_saddle(pes, system, saddle)?;
    let over = beta / crossover_beta_of(&modes)?;
    let stable = modes.values.iter().copied().filter(|value| *value > 0.0);
    let reference = stable.fold(f64::INFINITY, f64::min);
    if !(over > 1.0 && reference.is_finite()) {
        return Ok(None);
    }
    let free = rigid > 0 && turns_freely(pes, system, &modes)?;
    let n = beads_for(pes, system, beta, orbit, &modes, free)?.max(BEADS);
    let mut ring = thrifty_ring(pes, system, beta, n, free);
    ring.rigid = rigid;
    ring.most_hvps = (HESSIANS * n * ring.d) as u64;
    let mut start = beads_on(&ring, orbit)?;
    widen(&mut start, ring.d, widening(n, over));
    if free {
        ring.gradient(&start)?;
    }
    let needed = own == Own::Refused;
    if softest_across(&mut ring, &start, needed)?.is_none() {
        return Ok(None);
    }
    let y = ring.relax(start)?;
    let Some(across) = softest_across(&mut ring, &y, needed)? else {
        return Ok(None);
    };
    let mut across = across.into_iter().peekable();
    let Some((value, mode)) = across.next() else {
        return Ok(None);
    };
    let mut found = Along {
        ratio: value / reference,
        second: across.peek().map(|(second, _)| second / reference),
        over,
        shift: None,
        error: None,
        energies: 0.0,
        integrated: false,
        refusal: None,
        ridge: false,
        turns: false,
        beside: None,
        of_next: false,
        gradient: None,
    };
    if look == Look::Ratio {
        return Ok(Some(found));
    }
    if value <= 0.0 {
        let reason = "the orbit is unstable against it on the beads of the integral";
        found.refusal = Some(reason.to_string());
        return Ok(Some(found));
    }
    let step = ring.step;
    let first = |value: f64| (FIRST / (step * value.max(LEAST * reference))).sqrt();
    let mut explore = |value: f64, mode: Vec<f64>, found: &mut Along| {
        let most = ring.hvps + (HESSIANS * n * ring.d) as u64;
        ring.most_hvps = most;
        let coarse = (COARSE * n as f64).ceil() as usize;
        let coarse = (coarse, system, beta, (orbit, from_saddle), over, free);
        if let Err(error) = explore(&mut ring, &y, (value, mode), first(value), coarse, found) {
            found.integrated = false;
            found.refusal = Some(error.to_string());
        }
    };
    let unknown = found.clone();
    explore(value, mode, &mut found);
    let mut looked = vec![found];
    for (next, mode) in across {
        let (first, last) = (&looked[0], &looked[looked.len() - 1]);
        let goes_on = if first.needs_integral() {
            looked.len() == 1 && next < CLOSE * value
        } else {
            !last.needs_integral()
        };
        // Where the last one already leaves the row uncertain the places add nothing.
        if !(goes_on && last.is_known()) {
            break;
        }
        let mut found = unknown.clone();
        explore(next, mode, &mut found);
        if !first.needs_integral() && found.integrated {
            return Ok(Some(Along {
                second: Some(next / reference),
                beside: Beside::of(&looked, false),
                of_next: true,
                ..found
            }));
        }
        looked.push(found);
    }
    let found = looked.remove(0);
    let both = found.needs_integral() && looked.iter().any(Along::needs_integral);
    Ok(Some(Along {
        beside: Beside::of(&looked, both),
        ..found
    }))
}

/// Gradient at the saddle of the coordinate along `mode`, a mass-weighted mean over a
/// ring with the mean Cartesian place `place`. The ring is turned to lie on the saddle, and
/// what moves the whole molecule is left out.
fn gradient_at_saddle(
    system: &ColdSystem<'_>,
    mut mode: Vec<f64>,
    place: &[f64],
) -> Result<Vec<f64>, SiError> {
    let masses = system.masses;
    if system_motion(system)? != ExternalMotion::None {
        let centred = |x: &[f64]| -> Vec<f64> {
            let total: f64 = masses.iter().step_by(3).sum();
            let centre = [0, 1, 2].map(|axis| {
                let each = x.iter().zip(masses).skip(axis).step_by(3);
                each.map(|(x, mass)| mass * x).sum::<f64>() / total
            });
            (x.iter().zip(centre.iter().cycle()))
                .map(|(x, centre)| x - centre)
                .collect()
        };
        let turn = best_rotation(&centred(place), &centred(system.x_ts), masses)?;
        for atom in mode.chunks_exact_mut(3) {
            let at = [atom[0], atom[1], atom[2]];
            for (row, v) in turn.chunks_exact(3).zip(atom) {
                *v = row.iter().zip(&at).map(|(r, v)| r * v).sum();
            }
        }
        let (rigid, _, _) = eckart_basis(system.x_ts, masses)?;
        let width = rigid.len() / mode.len();
        for k in 0..width {
            let column = || rigid.iter().skip(k).step_by(width);
            let part: f64 = column().zip(&mode).map(|(q, v)| q * v).sum();
            for (v, q) in mode.iter_mut().zip(column()) {
                *v -= part * q;
            }
        }
    }
    Ok((mode.iter().zip(masses))
        .map(|(v, mass)| v * mass.sqrt())
        .collect())
}

/// Places along one direction, and the error of the number of beads where it is
/// integrated.
fn explore<P: Pes>(
    ring: &mut super::Ring<'_, P>,
    y: &[f64],
    (value, mode): (f64, Vec<f64>),
    first: f64,
    (coarse, system, beta, (orbit, from_saddle), over, free): (
        usize,
        &ColdSystem<'_>,
        f64,
        (&Orbit, f64),
        f64,
        bool,
    ),
    found: &mut Along,
) -> Result<(), SiError> {
    let rigid = ring.rigid;
    let mut valley = Valley::new(Bent::new(ring, y.to_vec(), value, mode)?, value);
    measure(&mut valley, first, found)?;
    count_energies(&valley, beta, from_saddle, found);
    let (looks, shape) = (valley.ways.map(|way| way.places), valley.shape);
    let plane = valley.bent.frame.plane;
    if let (true, Some(shift), Some(shape)) = (found.integrated, found.shift, shape) {
        // Where the smaller ring gives nothing, the part of the change that its error
        // was never above stands in for it.
        let smaller = thrifty_ring(ring.pes, system, beta, coarse, free);
        let beads = error_of_beads(smaller, rigid, (orbit, over), &looks, (&shape, &plane));
        let beads = beads.ok().flatten().unwrap_or(LARGE * shift.size());
        found.error = found.error.map(|error| error + beads);
        let d = ring.d;
        let place = mean_bead(&ring.cartesian(y), d);
        found.gradient = Some(gradient_at_saddle(system, mean_bead(&plane, d), &place)?);
    }
    Ok(())
}

/// Two places on each side. Gives the change where these show that it is small.
fn look_along<P: Pes>(
    valley: &mut Valley<'_, '_, P>,
    first: f64,
) -> Result<Option<Change>, SiError> {
    let curvature = 0.5 * valley.bent.curvature;
    valley.go(0, first, None)?;
    let guess = (valley.ways[0].places.first()).map(|_| {
        let side = &valley.ways[0].side;
        let twice = [-2.0 * first];
        let across = super::combine(&valley.bent.frame.plane, 1, &twice, 1);
        (side.held.ring().iter().zip(&across))
            .map(|(y, a)| y + a)
            .collect()
    });
    valley.go(1, first, guess)?;
    let large = (valley.ways.iter().flat_map(|way| &way.places)).any(|place| {
        let action = place.action - curvature * place.r.powi(2);
        let most = action.abs().max(place.prefactor.abs());
        most.max((action - place.prefactor).abs()) > LARGE
    });
    if large || valley.ways.iter().any(|way| way.end.is_some()) {
        return Ok(None);
    }
    for way in 0..2 {
        let fall = (SECOND - valley.ways[way].last().1).max(0.5);
        let r = valley.ways[way].next(fall);
        valley.go(way, r, None)?;
        if valley.ways[way].has_open() {
            valley.refine(way)?;
        }
    }
    if !(valley.ways.iter()).all(|way| way.end.is_none() && way.is_known()) {
        return Ok(None);
    }
    let shift = valley.change(false, false)?;
    Ok(shift.filter(|shift| !shift.is_large()))
}

/// Looks along the direction and integrates over it where that is needed.
fn measure<P: Pes>(
    valley: &mut Valley<'_, '_, P>,
    first: f64,
    found: &mut Along,
) -> Result<(), SiError> {
    found.shift = look_along(valley, first)?;
    if found.shift.is_some() {
        return Ok(());
    }
    for way in 0..2 {
        valley.refine(way)?;
        while valley.ways[way].end.is_none() && valley.ways[way].places.len() < PLACES {
            let r = valley.ways[way].next(STEP);
            valley.go(way, r, None)?;
            valley.refine(way)?;
        }
        if valley.ways[way].end.is_none() {
            valley.ways[way].end = Some(Halt::Lost("the integrand does not fall".to_string()));
        }
        if matches!(valley.ways[way].end, Some(Halt::Ridge)) {
            break;
        }
    }
    for way in 0..2 {
        valley.fill(way)?;
    }
    found.refusal = valley.refusal();
    found.ridge = valley.has_ridge();
    found.turns = valley.has_turned() && !found.ridge && !valley.has_open();
    if found.refusal.is_none() {
        if let Some(shift) = valley.change(true, false)? {
            let few = valley.change(false, true)?;
            // Half the distance of the places takes a sixteenth of the error of a cubic
            // spline, and a quarter allows for a corner between two of them.
            let places = few.map_or(LARGE * shift.size(), |few| {
                0.25 * (few.whole - shift.whole).abs()
            });
            let ends = valley
                .ways
                .iter()
                .map(|way| (-way.last().1).exp())
                .sum::<f64>();
            found.shift = Some(shift);
            found.error = Some(places + ends);
            found.integrated = true;
            return Ok(());
        }
        let reason = if valley.shape.is_none() {
            "the direction turns along the path, so the motion along it is not that of one \
             coordinate"
        } else {
            "the other motions beside it leave too few places for its potential"
        };
        found.refusal = Some(reason.to_string());
    }
    let size = if found.turns {
        let orbit = Place::orbit();
        valley.change_of_a_turn(&valley.kept(&orbit, false))?
    } else if found.ridge || valley.ways.iter().all(Way::is_known) {
        valley.change(false, false)?
    } else {
        None
    };
    // What the look has said of a ridge goes past its top.
    if size.is_some() || found.ridge {
        found.shift = size;
    }
    Ok(())
}

/// What a jump of the energy adds to the bar of a row, where the energies move the change by
/// `moved`. That bar has `from_saddle` already, and one jump can be on both ways. Refused
/// above the limit.
fn beside_the_orbit(moved: f64, from_saddle: f64, beta: f64) -> Result<f64, SiError> {
    let [taken, energies] = held_action::beside_orbit(0.0, from_saddle, &[moved], 0.0, beta)?;
    Ok((taken + energies).max(0.0))
}

/// Puts a jump of the energy along the direction into what is found. Where it is too large
/// nothing is known of the change.
fn count_energies<P: Pes>(
    valley: &Valley<'_, '_, P>,
    beta: f64,
    from_saddle: f64,
    found: &mut Along,
) {
    let energies = match (valley.jumps_down(), found.shift) {
        (Err(error), _) => Err(error),
        (Ok(true), _) => {
            found.ridge = false;
            Err(SiError::runtime(format!(
                "the energies of the surface {MISFIT}: they fall along the direction where the \
                 gradients do not. {WRONG_STATE}"
            )))
        }
        (Ok(false), None) => return,
        (Ok(false), Some(shift)) => valley.energies((shift, found.turns), beta, from_saddle),
    };
    match energies {
        Ok(energies) => found.energies = energies,
        Err(error) => {
            (found.shift, found.error, found.integrated) = (None, None, false);
            found.refusal = Some(error.to_string());
        }
    }
}

/// The place beside the nearest one that shows the error of the number of beads. A side
/// that lost every ring between the orbit and a first place far out has none.
fn farther(places: &[Place]) -> Option<&Place> {
    let far = places.iter().position(|place| place.fall() > 2.0)?;
    places.get(far.max(1))
}

/// What a smaller ring says about the error of the number of beads. It goes to the
/// nearest and to one farther place on each side.
fn error_of_beads<P: Pes>(
    mut ring: super::Ring<'_, P>,
    rigid: usize,
    (orbit, over): (&Orbit, f64),
    looks: &[Vec<Place>; 2],
    (shape, plane): (&Shape, &[f64]),
) -> Result<Option<f64>, SiError> {
    let (n, d) = (ring.n, ring.d);
    ring.rigid = rigid;
    let mut start = beads_on(&ring, orbit)?;
    widen(&mut start, d, widening(n, over));
    let y = ring.relax(start)?;
    let softest = softest_across(&mut ring, &y, false)?;
    let Some(across) = softest.filter(|across| across[0].0 > 0.0) else {
        return Ok(None);
    };
    // Directions can change places on the smaller ring.
    let alike =
        |mode: &[f64]| dot(&mode[..d], &plane[..d]).abs() / dot(&mode[..d], &mode[..d]).sqrt();
    let nearest = |a: &Direction, b: &Direction| alike(&a.1).total_cmp(&alike(&b.1));
    let Some((value, mut mode)) = across.into_iter().max_by(nearest) else {
        return Ok(None);
    };
    if dot(&mode[..d], &plane[..d]) < 0.0 {
        mode.iter_mut().for_each(|v| *v = -*v);
    }
    let finer = shape.amplitude.len() as f64 / n as f64;
    let mut coarse = Valley::new(Bent::new(&mut ring, y, value, mode)?, value);
    let mut fine: Vec<Place> = Vec::new();
    for (way, places) in looks.iter().enumerate() {
        let Some(far) = farther(places) else {
            return Ok(None);
        };
        for place in [&places[0], far] {
            let guess = coarse.bent.copied(&place.moved);
            // The same place has a length that goes with the root of the beads.
            coarse.go(way, place.r / finer.sqrt(), Some(guess))?;
            fine.push(place.clone());
        }
    }
    if coarse.ways.iter().any(|way| way.places.len() != 2) {
        return Ok(None);
    }
    let orbit = Place::orbit();
    let mut places: Vec<&Place> = fine.iter().chain([&orbit]).collect();
    places.sort_by(|a, b| a.z.total_cmp(&b.z));
    let change = shape
        .change(&places, false)?
        .zip(coarse.change(false, false)?);
    // The error of a ring falls as the square of its beads.
    Ok(change.map(|(fine, coarse)| (fine.whole - coarse.whole).abs() / (finer.powi(2) - 1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BETA: f64 = 20.0;
    const SQUARE: f64 = 0.04;

    /// `ln Tr exp(-βH)` of a unit mass with this potential, from its levels on a grid.
    fn levels(potential: impl Fn(f64) -> f64) -> f64 {
        let (points, end) = (161, 14.0);
        let spacing = 2.0 * end / (points - 1) as f64;
        let mut matrix = vec![0.0; points * points];
        for i in 0..points {
            for j in 0..points {
                let apart = i.abs_diff(j) as f64;
                let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                matrix[i * points + j] = if i == j {
                    PI * PI / (6.0 * spacing * spacing) + potential(spacing * i as f64 - end)
                } else {
                    sign / (apart * spacing).powi(2)
                };
            }
        }
        let (values, _) = linalg::eigh(&matrix, points).expect("levels");
        let sum: f64 = values.iter().map(|e| (-BETA * (e - values[0])).exp()).sum();
        sum.ln() - BETA * values[0]
    }

    /// The change for a particle that feels the same at every bead, with the wall
    /// `held x⁴` and with a determinant of the others that adds `extra x²`.
    fn change(held: f64, extra: f64, beads: usize, apart: f64) -> Change {
        let n = beads / 2;
        let step = BETA / beads as f64;
        let shape = Shape {
            step,
            eigenvalue: SQUARE,
            amplitude: vec![1.0 / (n as f64).sqrt(); n],
        };
        let own = |x: f64| {
            let felt = vec![SQUARE + 12.0 * held * x * x; n];
            shape.held(&felt).expect("a ring").expect("a sign")
        };
        let places: Vec<Place> = (-6..=6)
            .map(|i| {
                let x = apart * f64::from(i);
                let z = x * (n as f64).sqrt();
                let slope = BETA * (SQUARE * x + 4.0 * held * x.powi(3)) / (n as f64).sqrt();
                Place {
                    r: z.abs(),
                    z,
                    action: BETA * (0.5 * SQUARE * x * x + held * x.powi(4)),
                    prefactor: own(0.0) - own(x) - BETA * extra * x * x,
                    slope: slope * z.signum(),
                    ..Place::orbit()
                }
            })
            .collect();
        let places: Vec<&Place> = places.iter().collect();
        shape
            .change(&places, true)
            .expect("a sum")
            .expect("a change")
    }

    #[test]
    fn a_particle_that_moves_the_same_all_along_has_the_sum_over_its_levels() {
        let harmonic = levels(|x| 0.5 * SQUARE * x * x);
        for (held, extra) in [(0.0, 0.0), (0.004, 0.0), (0.004, 0.01), (0.002, -0.004)] {
            let own = |x: f64| 0.5 * SQUARE * x * x + held * x.powi(4);
            let whole = levels(|x| own(x) + extra * x * x) - harmonic;
            let action = levels(own) - harmonic;
            let found = change(held, extra, 64, 0.8);
            assert!((found.whole - whole).abs() < 0.01, "{found:?} {whole}");
            assert!((found.action - action).abs() < 0.01, "{found:?} {action}");
            assert!(found.spread < 1e-6, "{found:?}");
        }
    }

    /// The places end at 0.9, where the integrand has fallen by 13. The wave goes further.
    #[test]
    fn the_grid_holds_the_wave_under_a_steep_wall() {
        let held = 1.0;
        let walled = |x: f64| {
            let beyond = (x.abs() - 0.9).max(0.0);
            let end = x.abs().min(0.9);
            0.5 * SQUARE * x * x
                + held * end.powi(4)
                + 4.0 * held * end.powi(3) * beyond
                + 6.0 * held * (end * beyond).powi(2)
        };
        let whole = levels(walled) - levels(|x| 0.5 * SQUARE * x * x);
        // With one step a bead the 32 beads are off by 7 % of the change.
        for beads in [256, 32] {
            let found = change(held, 0.0, beads, 0.15);
            assert!(
                (found.whole - whole).abs() < 0.02 * whole.abs(),
                "{beads}: {found:?} {whole}"
            );
        }
    }

    /// The wave of a stiff motion reaches far beyond places that hold its warm ring.
    #[test]
    fn a_stiff_harmonic_motion_has_no_change() {
        let (n, step, eigenvalue) = (32, BETA / 64.0, 400.0 * SQUARE);
        let shape = Shape {
            step,
            eigenvalue,
            amplitude: vec![1.0 / (n as f64).sqrt(); n],
        };
        let places = [-1.0, -0.5, 0.0, 0.5, 1.0].map(|part| {
            let z = part * (0.5 / (step * eigenvalue)).sqrt();
            Place {
                r: z.abs(),
                z,
                action: step * eigenvalue * z * z,
                slope: 2.0 * step * eigenvalue * z.abs(),
                ..Place::orbit()
            }
        });
        let places: Vec<&Place> = places.iter().collect();
        let change = shape.change(&places, false).expect("a sum");
        let change = change.expect("a change");
        assert!(change.whole.abs() < 1e-3, "{change:?}");
    }

    /// The integrand falls by the determinant alone while the wall is still low.
    #[test]
    fn a_way_goes_on_while_the_action_is_low() {
        let place = |action: f64, prefactor: f64| Place {
            action,
            prefactor,
            ..Place::orbit()
        };
        assert!(!place(0.8, -9.4).is_end());
        assert!(!place(9.0, 0.0).is_end());
        assert!(place(4.0, -6.0).is_end());
    }

    #[test]
    fn an_integrand_that_has_not_fallen_gives_no_change() {
        let shape = Shape {
            step: 1.0,
            eigenvalue: SQUARE,
            amplitude: vec![1.0; 8],
        };
        let place = |z: f64| Place {
            r: z.abs(),
            z,
            action: SQUARE * z * z,
            prefactor: 0.0,
            slope: 2.0 * SQUARE * z.abs(),
            ..Place::orbit()
        };
        let places = [-4.0, -2.0, 0.0, 2.0, 4.0].map(place);
        let places: Vec<&Place> = places.iter().collect();
        assert_eq!(shape.change(&places, true).expect("a sum"), None);
        assert!(shape.change(&places, false).expect("a sum").is_some());
    }

    /// Both have moved as far, but only on the circle the ring gets free across the direction.
    #[test]
    fn a_turn_on_a_circle_is_told_from_a_valley_that_bends_as_much() {
        let place = |turn: f64, growth: f64| Place {
            r: 600.0 * turn.sin(),
            prefactor: growth * -turn.cos().ln(),
            moved: vec![600.0 * turn.sin(), 0.0, 600.0 * (1.0 - turn.cos())],
            ..Place::orbit()
        };
        let far = place(1.4, 1.0);
        let (turn, radius) = far.turn();
        assert!((turn - 1.4).abs() < 1e-9 && (radius - 600.0).abs() < 1e-6);
        assert!((far.end_of_turn() - 600.0 * TURN.sin()).abs() < 1e-6);
        assert!(far.is_turned(TURN) && !place(1.2, 1.0).is_turned(TURN));
        assert!(!place(1.4, -2.4).is_turned(TURN));
        assert!(!Place::orbit().is_turned(TURN));
    }

    /// Water on a ring that lies turned and moved against the saddle.
    #[test]
    fn the_gradient_of_a_direction_is_in_the_frame_of_the_saddle() {
        let saddle = [0.0, 0.0, 0.0, 1.4, 1.1, 0.0, -1.4, 1.1, 0.0];
        let masses = [16.0, 16.0, 16.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let system = ColdSystem {
            x_ts: &saddle,
            masses: &masses,
            e_ts: 0.0,
            molecule: true,
            periodic: false,
        };
        let (c, s) = (0.6, 0.8);
        let turned = |x: &[f64], by: f64| -> Vec<f64> {
            (x.chunks_exact(3))
                .flat_map(|x| [c * x[0] - s * x[1] + by, s * x[0] + c * x[1], x[2] - by])
                .collect()
        };
        // The bond of the second atom gets longer. Its mass-weighted direction has a part that
        // moves the whole molecule, and the gradient of an internal coordinate has none.
        let length = f64::hypot(1.4, 1.1);
        let along = [1.4 / length, 1.1 / length, 0.0];
        let bond: Vec<f64> = [along.map(|v| -v), along, [0.0; 3]].concat();
        let mode: Vec<f64> = bond
            .iter()
            .zip(&masses)
            .map(|(g, m)| g / m.sqrt())
            .collect();
        let place = turned(&saddle, 3.0);
        let found = gradient_at_saddle(&system, turned(&mode, 0.0), &place).expect("a gradient");
        for (found, right) in found.iter().zip(&bond) {
            assert!((found - right).abs() < 1e-9, "{found} {right}");
        }
        let shifted: Vec<f64> = (mode.iter().zip(&masses).enumerate())
            .map(|(i, (v, m))| v + if i % 3 == 1 { 0.3 * m.sqrt() } else { 0.0 })
            .collect();
        let found = gradient_at_saddle(&system, turned(&shifted, 0.0), &place).expect("a gradient");
        assert!(found.iter().zip(&bond).all(|(a, b)| (a - b).abs() < 1e-9));
    }

    #[test]
    fn a_node_along_the_path_makes_no_other_direction() {
        let bends = [0.9, 0.1, 1.0, 0.0, 0.9, -0.1];
        let node = [0.9, 0.1, 0.0, 0.0, -0.9, 0.1];
        let other = [-0.1, 0.9, 0.0, 1.0, 0.1, 0.9];
        assert!(is_same_direction(&bends, &node, 2));
        assert!(!is_same_direction(&bends, &other, 2));
    }

    #[test]
    fn a_side_with_one_place_has_no_farther_one() {
        let place = |action: f64| Place {
            action,
            ..Place::orbit()
        };
        let seen = |falls: &[f64]| {
            let places: Vec<Place> = falls.iter().map(|fall| place(*fall)).collect();
            farther(&places).map(Place::fall)
        };
        assert_eq!(seen(&[12.0]), None);
        assert_eq!(seen(&[12.0, 14.0]), Some(14.0));
        assert_eq!(seen(&[0.5, 1.5, 3.0, 5.0]), Some(3.0));
        assert_eq!(seen(&[0.5, 1.5]), None);
    }

    #[test]
    fn places_alone_give_the_classical_change() {
        let change = |held: f64, extra: f64| {
            let places: Vec<Place> = (-8..=8)
                .map(|i| {
                    let z = 0.75 * f64::from(i);
                    Place {
                        r: z.abs(),
                        z,
                        action: 0.5 * z * z + held * z.powi(4),
                        prefactor: -extra * z * z,
                        slope: (z + 4.0 * held * z.powi(3)) * z.signum(),
                        ..Place::orbit()
                    }
                })
                .collect();
            let places: Vec<&Place> = places.iter().collect();
            of_places(&places, 1.0).expect("a sum").expect("a change")
        };
        let none = change(0.0, 0.0);
        assert!(none.size() < 1e-9, "{none:?}");
        let stiffer = change(0.0, 0.25);
        assert!((stiffer.whole + 0.5 * 1.5_f64.ln()).abs() < 1e-3);
        assert!(stiffer.action.abs() < 1e-9);
        // The first orders of x⁴ are -3h + 48h².
        let held = change(1e-3, 0.0);
        assert!((held.whole + 0.003 - 48e-6).abs() < 1e-5, "{held:?}");
    }

    #[test]
    fn a_direction_that_turns_back_along_the_path_has_no_shape() {
        let turns = [1.0, 0.0, 0.5, 0.0, -0.5, 0.0];
        assert!(Shape::new(1.0, SQUARE, &turns, 2).is_none());
        let curves = [1.0, 0.0, 0.8, 0.6, 0.3, 0.9];
        let shape = Shape::new(1.0, SQUARE, &curves, 2).expect("a shape");
        assert!(shape.amplitude.iter().all(|a| *a > 0.0));
    }

    /// A way with these distances, actions and slopes.
    fn way(places: &[[f64; 3]]) -> Way {
        let side = Side {
            direction: [1.0, 0.0],
            held: super::super::Held {
                trail: vec![(0.0, Vec::new())],
                slope: 0.0,
            },
            kept: None,
        };
        Way {
            before: side.clone(),
            side,
            places: (places.iter())
                .map(|&[r, action, slope]| Place {
                    r,
                    z: r,
                    action,
                    slope,
                    ..Place::orbit()
                })
                .collect(),
            losses: 0,
            end: None,
        }
    }

    /// A harmonic valley whose energy, and not its slope, moves by `step` past 1.2.
    fn stepped(step: f64) -> Way {
        way(&[0.5, 1.0, 1.5, 2.0].map(|r| {
            let step = if r > 1.2 { step } else { 0.0 };
            [r, 0.5 * r * r + step, r]
        }))
    }

    #[test]
    fn the_slopes_give_the_action_without_a_step_of_the_energy() {
        let way = stepped(0.3);
        let orbit = Place::orbit();
        let mut places: Vec<Place> = way.places.clone();
        for place in &mut places {
            place.z = -place.r;
        }
        let mut both: Vec<&Place> = places.iter().rev().chain([&orbit]).collect();
        both.extend(&way.places);
        for (place, given) in by_slopes(&both).expect("slopes").iter().zip(both) {
            assert!((place.action - 0.5 * given.r.powi(2)).abs() < 1e-12);
            assert_eq!((place.z, place.slope), (given.z, given.slope));
        }
    }

    #[test]
    fn a_fall_of_the_energies_alone_is_no_ridge() {
        let falls = |way: &Way| {
            assert!(way.up_to_the_ridge().is_some());
            way.only_energies_fall().expect("slopes")
        };
        assert!(falls(&stepped(-0.9)));
        let ridge =
            [0.5, 1.0, 1.5, 2.0].map(|r: f64| [r, r * r - 0.4 * r.powi(3), 2.0 * r - 1.2 * r * r]);
        assert!(!falls(&way(&ridge)));
    }

    #[test]
    fn a_jump_that_the_orbit_has_too_counts_once() {
        let adds = |moved, from_saddle| beside_the_orbit(moved, from_saddle, 2e3).expect("small");
        let near = |value: f64, right: f64| assert!((value - right).abs() < 1e-14, "{value}");
        near(adds(-0.08, 0.0), 0.08);
        // The orbit alone is on the other state, and the places beside it are not.
        near(adds(0.1, 0.1), 0.0);
        near(adds(0.07, 0.1), 0.0);
        near(adds(0.0, -0.1), 0.0);
        // Two jumps.
        near(adds(-0.05, 0.1), 0.05);
        beside_the_orbit(-0.15, 0.1, 2e3).expect_err("both are above the limit");
    }

    #[test]
    fn a_way_is_known_only_where_nothing_speaks_for_a_second_valley() {
        let harmonic = [1.0, 2.0].map(|r| [r, 0.5 * r * r, r]);
        assert!(way(&harmonic).is_known());
        assert!(!way(&harmonic[..1]).is_known());
        // The slope no longer rises, as below the top of a ridge.
        let mut bent = harmonic;
        bent[1] = [2.0, 1.6, 1.1];
        assert!(way(&bent).bends_over() && !way(&bent).is_known());
        // Far enough down, a valley behind the last place no longer counts.
        let far = [[1.0, 0.5, 1.0], [2.0, 2.0, 2.0], [4.0, 6.0, 2.0]];
        assert!(way(&far).is_known());
        // A wide step that no place in its middle has confirmed.
        let mut wide = way(&harmonic);
        wide.places[1].open = true;
        assert!(wide.has_open() && !wide.is_known());
        // Both slopes lead into a ridge between the places, and the actions do not show it.
        let hidden = way(&[[1.0, 0.5, 1.0], [2.0, 2.0, 6.0], [4.0, 3.0, 6.0]]);
        assert!(!hidden.places[2].open && hidden.is_open(2));
        // Neither place behind the top is much lower than the one before it.
        let ridge = way(&[[1.0, 0.5, 1.0], [2.0, 1.0, -0.1], [3.0, 0.9, -0.1]]);
        assert_eq!(ridge.up_to_the_ridge(), Some(2));
    }
}
