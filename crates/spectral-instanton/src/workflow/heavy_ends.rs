//! A light atom that hops between two heavy ends.
//!
//! The ends turn around slowly, and the light atom can come back from the far one
//! before they part. No orbit has these returns. In collinear models with an exact
//! rate they moved `ln κ` by up to 3, in either direction, because the waves of the
//! returns add up. In space the light atom can miss the far end.

use std::collections::BTreeSet;

use serde::Serialize;

use super::{
    effective_temperature, row_is_refused, Geometry, RateRecord, WorkflowConfig, WorkflowReport,
    UNCERTAIN,
};
use crate::cbe::SaddleModes;
use crate::held::FreeCoordinates;
use crate::soft_mode::erfcx;
use crate::units::ANGSTROM_TO_BOHR;
use crate::{Pes, SiError, KB_DEFAULT};

/// Angle in degrees between the valleys of the two sides from which on the ends are
/// not heavy. In collinear models every rate outside its bar for this reason was
/// below it, and all with a light end were at 37 or more.
const LARGEST_ANGLE: f64 = 33.0;
/// Share of the trajectories without a return below which a rate on a line has no known
/// error. The waves can then cancel or add up by far more than the share says. Chosen on
/// collinear models with an exact rate. It has no use in space: Cl + HCl and Cl + DCl have
/// more returns than that, and their rates agree with the exact ones within the bar.
const SMALLEST_SHARE: f64 = 0.9;
/// Starts on either way.
const STARTS: usize = 32;
/// Change in bohr of the difference of the two distances of the light atom at which a
/// trajectory is at the foot of the barrier.
const FOOT: f64 = 1.0;
/// Distance in bohr of the light atom from one of the ends at which they have parted.
const APART: f64 = 7.5;
const MOST_STEPS: usize = 4000;
/// Largest displacement in bohr of an atom along the straight line of a mode in space. A
/// soft rotation leads far away from its own path on such a line.
const LONGEST_LINE: f64 = 0.6;
/// Two atoms are bonded up to this many times the sum of their covalent radii.
const BONDED: f64 = 1.3;
/// Curvature against that of the barrier below which a surface does not feel a motion.
const FLAT: f64 = 1e-4;
/// Smallest squared cosine of the angle at the saddle between the way of the light atom and
/// the line of the two ends. One that crosses this line does not go from end to end.
const ALONG: f64 = 0.5;
/// Share of a motion that is not one of the whole molecule below which it is only that.
const TURN: f64 = 1e-6;

/// The three numbers of each start for one slow mode: scrambled Sobol points, times
/// `2^30`. The limits above were tested with these.
const POINTS: [[u32; 3]; STARTS] = [
    [913309191, 1000046633, 389465047],
    [58516334, 435335371, 955772077],
    [359044752, 655853623, 4245017],
    [544574457, 92190933, 797043043],
    [776190342, 799166137, 850945289],
    [458269935, 231439963, 494488179],
    [223006993, 858670759, 634282183],
    [945409144, 289896005, 168775613],
    [1020794173, 569210954, 552337613],
    [164300884, 59001000, 254619575],
    [533822890, 1029795924, 932840707],
    [717381827, 520634550, 408627833],
    [619991740, 903132890, 90351123],
    [300371925, 398296632, 715360617],
    [134036011, 693681860, 303342557],
    [854468418, 187797030, 1037405351],
    [827500043, 733664701, 229099021],
    [71416674, 164881759, 577169783],
    [308006556, 926342563, 449954755],
    [659084277, 358608193, 890301625],
    [696181130, 1065556781, 673800403],
    [476970211, 501885903, 132665257],
    [175606045, 588190515, 1063216413],
    [1063556212, 23471057, 278809191],
    [1004883249, 835464670, 981271831],
    [251023448, 329588028, 364653165],
    [418129318, 759178688, 755695833],
    [771700943, 254350626, 46804899],
    [600378032, 636871502, 536060873],
    [383391705, 127718316, 808619187],
    [12608039, 964291408, 142976519],
    [903053134, 454089650, 658803069],
];

/// Covalent radii in ångström from hydrogen to radon (Cordero et al., 2008).
const RADII: [f64; 86] = [
    0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05,
    1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20,
    1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44,
    1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96,
    1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32,
    1.45, 1.46, 1.48, 1.40, 1.50, 1.50,
];

/// A light atom between two heavy ends, and what is known about its returns.
#[derive(Clone, Debug, Serialize)]
pub struct HeavyEnds {
    /// Counted from zero, as every atom here.
    pub light_atom: usize,
    /// The bonded pieces that are left without the light atom.
    pub ends: [Vec<usize>; 2],
    /// Angle in degrees between the valleys of the two sides, from the masses.
    pub angle_degrees: f64,
    /// Whether the light atom cannot move aside, or the surface does not feel it. The turn of
    /// a whole bent molecule is no move aside.
    pub on_a_line: bool,
    /// The trajectories of `returns_by_trajectories`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub returns: Option<Returns>,
}

/// Classical trajectories from the saddle, with the slow motion of every mode across the
/// path drawn from its own energy.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Returns {
    /// Share that reacts.
    pub reacting: Option<f64>,
    /// Share that would react if every trajectory stopped at the foot of the barrier.
    pub reacting_to_foot: Option<f64>,
    /// The first over the second: the share that does not come back from the far end.
    pub share: Option<f64>,
    /// What it adds to the bar of `recommended`. Only on a line, see `SMALLEST_SHARE`.
    pub bar: Option<f64>,
    /// Gradients. Rows at and below the crossover temperature share one set, and the
    /// first of them has its count.
    pub forces: u64,
    pub refusal: Option<String>,
}

/// The atoms of the hop, with the modes of the saddle on all coordinates.
struct Hop {
    light: usize,
    /// The atom of each end that the light one is closest to.
    contact: [usize; 2],
    ends: [Vec<usize>; 2],
    angle: f64,
    on_a_line: bool,
    /// Mass-weighted curvature of each mode, and the displacement in bohr for a unit of
    /// its mass-weighted amplitude. The first one is the unstable mode.
    modes: Vec<(f64, Vec<f64>)>,
}

/// Mark the rows with a light atom between two heavy ends on a line, or widen their bars
/// by what trajectories say about its returns. In space the row is only warned about. Only
/// the trajectories call the surface.
pub(super) fn charge<P: Pes>(
    config: &WorkflowConfig,
    geometry: &Geometry,
    free: Option<&FreeCoordinates>,
    pes: &mut P,
    report: &mut WorkflowReport,
    mut failure: impl FnMut(&mut P) -> Option<String>,
) {
    let modes = (report.crossover.as_ref()).and_then(|crossover| crossover.saddle.as_ref());
    let Some(hop) = modes.and_then(|modes| Hop::find(geometry, free, modes)) else {
        return;
    };
    let mut known: Vec<(f64, Returns)> = Vec::new();
    for row in &mut report.results {
        if row.recommended.is_none() || row_is_refused(row.status, row.refusal.is_some()) {
            continue;
        }
        let returns = config.returns_by_trajectories.then(|| {
            let beta = 1.0 / (KB_DEFAULT * effective_temperature(config, row.temperature_k));
            let beta = beta.min(std::f64::consts::TAU / hop.barrier());
            if let Some((_, same)) = known.iter().find(|(at, _)| *at == beta) {
                return Returns {
                    forces: 0,
                    ..same.clone()
                };
            }
            let started = std::time::Instant::now();
            let mut forces = 0;
            let shares = hop.shares(geometry, pes, beta, &mut forces);
            let shares = match failure(pes) {
                Some(reason) => Err(SiError::runtime(reason)),
                None => shares,
            };
            let returns = Returns::new(shares, forces, hop.on_a_line);
            row.wall_seconds += started.elapsed().as_secs_f64();
            known.push((beta, returns.clone()));
            returns
        });
        if let Some((total, returns)) = row.total_evaluations.as_mut().zip(returns.as_ref()) {
            total.forces += returns.forces;
            if let Some(all) = &mut total.gradient_equivalents {
                *all += returns.forces;
            }
        }
        judge(
            row,
            &hop.named(&geometry.symbols),
            hop.on_a_line,
            returns.as_ref(),
        );
        row.heavy_ends = Some(HeavyEnds {
            light_atom: hop.light,
            ends: hop.ends.clone(),
            angle_degrees: hop.angle,
            on_a_line: hop.on_a_line,
            returns,
        });
    }
}

/// On a line, put the returns into the bar where trajectories tell that there are few. Say
/// what is missing elsewhere.
fn judge(row: &mut RateRecord, hop: &str, on_a_line: bool, returns: Option<&Returns>) {
    let missing = "It can come back from the far end before the two part, and neither this rate \
                   nor its bar has that";
    let share = returns.and_then(|returns| returns.share);
    let came_back = |share: f64| 100.0 * (1.0 - share).max(0.0);
    let why = match (returns.and_then(|returns| returns.refusal.as_ref()), share) {
        (Some(reason), _) => format!("The trajectories that count this were refused: {reason}"),
        (None, Some(share)) => format!(
            "Here {:.0} of 100 came back, which does not say how far off this rate is",
            came_back(share)
        ),
        (None, None) => "returns_by_trajectories = true counts it".to_string(),
    };
    let text = match share.filter(|_| on_a_line) {
        Some(share) if share >= SMALLEST_SHARE => {
            let bar = (row.recommended.as_mut()).and_then(|best| best.bar.as_mut());
            if let Some((bar, more)) = bar.zip(returns.and_then(|returns| returns.bar)) {
                *bar += more;
            }
            return;
        }
        Some(share) => format!(
            "this rate is uncertain: {hop}. {missing}. Of 100 trajectories {:.0} came back, and \
             above {:.0} the waves of these returns can change the rate by far more than their \
             number",
            came_back(share),
            100.0 * (1.0 - SMALLEST_SHARE),
        ),
        None if on_a_line => format!(
            "this rate is uncertain: {hop}, and it cannot move aside. {missing}. In models on a \
             line that changed ln kappa by up to 3. {why}"
        ),
        None => {
            row.warn(&format!(
                "{hop}. {missing}. How far off that makes this rate is not known. Of 100 \
                 trajectories 2 to 9 came back on one surface of OH + CH4, and 16 to 32 on two of \
                 Cl + HCl and Cl + DCl. {why}"
            ));
            return;
        }
    };
    row.warn(&text);
    if row.status == "ok" {
        row.status = UNCERTAIN;
    }
}

impl Returns {
    fn new(shares: Result<[f64; 2], SiError>, forces: u64, on_a_line: bool) -> Self {
        /// A share below this is one of too few trajectories to divide by.
        const FEW: f64 = 0.02;
        match shares {
            Ok([reacting, to_foot]) => {
                let share = reacting.max(FEW) / to_foot.max(FEW);
                Self {
                    reacting: Some(reacting),
                    reacting_to_foot: Some(to_foot),
                    share: Some(share),
                    bar: (on_a_line && share >= SMALLEST_SHARE)
                        .then(|| (-rgsafemath_core::ln_certified(share)).max(0.0)),
                    forces,
                    refusal: None,
                }
            }
            Err(error) => Self {
                forces,
                refusal: Some(error.to_string()),
                ..Self::default()
            },
        }
    }
}

impl Hop {
    /// `None` where the atom that moves most along the unstable mode is not between two
    /// pieces, or one of them is light.
    fn find(
        geometry: &Geometry,
        free: Option<&FreeCoordinates>,
        saddle: &SaddleModes,
    ) -> Option<Self> {
        let x = &geometry.coordinates_bohr;
        let masses = &geometry.masses_au;
        if x.len() != 3 * geometry.symbols.len() {
            return None;
        }
        let kept = free.map_or(&masses[..], |free| free.masses());
        let mut modes: Vec<(f64, Vec<f64>)> = (saddle.values.iter().zip(&saddle.vectors))
            .map(|(value, vector)| {
                let step: Vec<f64> = (vector.iter().zip(kept))
                    .map(|(v, m)| v / m.sqrt())
                    .collect();
                (
                    *value,
                    free.map_or(step.clone(), |free| free.direction(&step)),
                )
            })
            .collect();
        modes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (barrier, unstable) = modes.first().filter(|(value, _)| *value < 0.0)?;
        let share = |atom: usize| -> f64 {
            (3 * atom..3 * atom + 3)
                .map(|dof| masses[dof] * unstable[dof].powi(2))
                .sum()
        };
        let atoms = geometry.symbols.len();
        let light = (0..atoms).max_by(|a, b| share(*a).total_cmp(&share(*b)))?;
        let radii: Vec<f64> = geometry
            .symbols
            .iter()
            .map(|symbol| radius(symbol))
            .collect();
        let near = |a: usize, b: usize| distance(x, a, b) / (radii[a] + radii[b]);
        let closest = |among: &dyn Fn(usize) -> bool| {
            (0..atoms)
                .filter(|&atom| atom != light && among(atom))
                .min_by(|a, b| near(light, *a).total_cmp(&near(light, *b)))
        };
        let first = closest(&|_| true)?;
        let to_first = between(x, light, first);
        let second = closest(&|atom| dot(to_first, between(x, light, atom)) < 0.0)?;
        let contact = [first.min(second), first.max(second)];
        let line = between(x, contact[0], contact[1]);
        let way = [0, 1, 2].map(|axis| unstable[3 * light + axis]);
        if dot(way, line).powi(2) < ALONG * dot(way, way) * dot(line, line) {
            return None;
        }
        // The atoms of a cell are taken where the file has them. The two contacts are
        // close because of the light atom, which is no bond.
        let piece = |from: usize| {
            let mut found = BTreeSet::from([from]);
            let mut open = vec![from];
            while let Some(atom) = open.pop() {
                for other in (0..atoms).filter(|&other| other != light) {
                    let pair = contact.contains(&atom) && contact.contains(&other);
                    if !pair && near(atom, other) < BONDED && found.insert(other) {
                        open.push(other);
                    }
                }
            }
            found
        };
        let ends = contact.map(piece);
        if !ends[0].is_disjoint(&ends[1]) {
            return None;
        }
        let light_mass = masses[3 * light];
        let cosine: f64 = (ends.iter())
            .map(|end| {
                let held = |atom: &usize| geometry.fixed[3 * atom..3 * atom + 3] == [true; 3];
                let mass: f64 = end.iter().map(|atom| masses[3 * atom]).sum();
                let ratio = if end.iter().any(held) {
                    0.0
                } else {
                    light_mass / mass
                };
                (1.0 + ratio).recip().sqrt()
            })
            .product();
        let angle = rgsafemath_core::acos_certified(cosine.min(1.0)).to_degrees();
        if angle >= LARGEST_ANGLE || angle.is_nan() {
            return None;
        }
        let on_a_line = geometry.fixed[3 * light..3 * light + 3].contains(&true)
            || curvature_aside(x, masses, &modes, light, contact) <= FLAT * barrier.abs();
        // The sign of an eigenvector is arbitrary, and the starts depend on it.
        let toward = |atoms: [usize; 2], step: &[f64]| {
            let line = between(x, atoms[0], atoms[1]);
            let moved = between(step, atoms[0], atoms[1]);
            dot(line, moved) / dot(line, line).sqrt()
        };
        let hop =
            |step: &[f64]| toward([contact[0], light], step) - toward([light, contact[1]], step);
        for (at, (_, step)) in modes.iter_mut().enumerate() {
            let largest = step
                .iter()
                .copied()
                .fold(0.0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
            let grows = if at == 0 {
                hop(step)
            } else {
                -toward(contact, step)
            };
            let sign = if grows.abs() > 1e-3 * largest.abs() {
                grows
            } else {
                largest
            };
            if sign < 0.0 {
                step.iter_mut().for_each(|entry| *entry = -*entry);
            }
        }
        Some(Self {
            light,
            contact,
            ends: ends.map(|end| end.into_iter().collect()),
            angle,
            on_a_line,
            modes,
        })
    }

    /// Frequency of the barrier.
    fn barrier(&self) -> f64 {
        self.modes[0].0.abs().sqrt()
    }

    fn named(&self, symbols: &[String]) -> String {
        let atoms = |end: &[usize]| {
            let names: Vec<_> = end
                .iter()
                .map(|&atom| format!("{}{atom}", symbols[atom]))
                .collect();
            names.join(" ")
        };
        format!(
            "the light atom {}{} hops between two heavy ends, {} and {}",
            symbols[self.light],
            self.light,
            atoms(&self.ends[0]),
            atoms(&self.ends[1]),
        )
    }

    /// Distance of the light atom from either contact.
    fn legs(&self, x: &[f64]) -> [f64; 2] {
        self.contact.map(|end| distance(x, self.light, end))
    }

    /// Shares of the trajectories that react, and that would if they stopped at the foot.
    fn shares<P: Pes>(
        &self,
        geometry: &Geometry,
        pes: &mut P,
        beta: f64,
        forces: &mut u64,
    ) -> Result<[f64; 2], SiError> {
        let start = &geometry.coordinates_bohr;
        let d = start.len();
        let numbers = uniform_numbers(2 * self.modes.len() - 1);
        let (across, momenta) = numbers.split_at(self.modes.len() - 1);
        let mut x = start.repeat(STARTS);
        for ((curvature, step), numbers) in self.modes[1..].iter().zip(across) {
            let amplitudes =
                self.slow_amplitudes(start, pes, beta, *curvature, step, numbers, forces)?;
            for (x, amplitude) in x.chunks_exact_mut(d).zip(amplitudes) {
                x.iter_mut()
                    .zip(step)
                    .for_each(|(x, step)| *x += amplitude * step);
            }
        }
        let mut v = vec![0.0; d * STARTS];
        for (at, ((_, step), numbers)) in self.modes.iter().zip(momenta).enumerate() {
            for (v, number) in v.chunks_exact_mut(d).zip(numbers) {
                let number = if at == 0 {
                    (-2.0 * rgsafemath_core::ln_certified(*number)).sqrt()
                } else {
                    normal(*number)
                };
                let speed = number / beta.sqrt();
                v.iter_mut()
                    .zip(step)
                    .for_each(|(v, step)| *v += speed * step);
            }
        }
        x.extend_from_within(..);
        v.extend(v.clone().iter().map(|v| -v));
        let fastest = self
            .modes
            .iter()
            .fold(0.0_f64, |most, mode| most.max(mode.0))
            .sqrt();
        let dt = (0.2 / self.barrier()).min(0.5 / fastest);
        let rate: Vec<f64> = (geometry.masses_au.iter().zip(&geometry.fixed))
            .map(|(mass, fixed)| if *fixed { 0.0 } else { 0.5 * dt / mass })
            .collect();
        let [a, c] = self.legs(start);
        let middle = a - c;
        let (mut foot, mut end) = (vec![0.0; 2 * STARTS], vec![0.0; 2 * STARTS]);
        let mut active: Vec<usize> = (0..2 * STARTS).collect();
        let mut gradient = gradients(pes, &x, d, forces)?;
        for _ in 0..MOST_STEPS {
            for k in 0..x.len() {
                v[k] -= rate[k % d] * gradient[k];
                x[k] += dt * v[k];
            }
            gradient = gradients(pes, &x, d, forces)?;
            for k in 0..x.len() {
                v[k] -= rate[k % d] * gradient[k];
            }
            let mut going = Vec::new();
            for (at, x) in x.chunks_exact(d).enumerate() {
                let [a, c] = self.legs(x);
                let moved = a - c - middle;
                let which = active[at];
                if foot[which] == 0.0 && moved.abs() > FOOT {
                    foot[which] = moved.signum();
                }
                if a.max(c) > APART {
                    end[which] = (a - c).signum();
                } else {
                    going.push(at);
                }
            }
            if going.len() < active.len() {
                let keep = |all: &[f64]| -> Vec<f64> {
                    going
                        .iter()
                        .flat_map(|at| &all[at * d..(at + 1) * d])
                        .copied()
                        .collect()
                };
                (x, v, gradient) = (keep(&x), keep(&v), keep(&gradient));
                active = going.iter().map(|at| active[*at]).collect();
            }
            if active.is_empty() {
                break;
            }
        }
        if active.len() == 2 * STARTS {
            return Err(SiError::runtime("no trajectory parted the two ends"));
        }
        let share = |side: &[f64]| {
            let over = |ways: &[f64]| ways.iter().filter(|side| **side > 0.0).count() as f64;
            (over(&side[..STARTS]) - over(&side[STARTS..])) / STARTS as f64
        };
        Ok([share(&end), share(&foot)])
    }

    /// Amplitudes of a mode from the Boltzmann factor of the energy along its line.
    #[allow(clippy::too_many_arguments)]
    fn slow_amplitudes<P: Pes>(
        &self,
        start: &[f64],
        pes: &mut P,
        beta: f64,
        curvature: f64,
        step: &[f64],
        numbers: &[f64],
        forces: &mut u64,
    ) -> Result<Vec<f64>, SiError> {
        const POINTS: usize = 49;
        const GRID: usize = 4001;
        if curvature <= 0.0 || curvature.is_nan() {
            return Err(SiError::runtime(
                "the energy at the saddle falls along a second mode",
            ));
        }
        let mut reach = 6.0 / (beta * curvature).sqrt();
        if !self.on_a_line {
            let largest = step
                .iter()
                .fold(0.0_f64, |most, entry| most.max(entry.abs()));
            reach = reach.min(LONGEST_LINE / largest);
        }
        let place =
            |at: usize, points: usize| reach * (2.0 * at as f64 / (points - 1) as f64 - 1.0);
        let points: Vec<f64> = (0..POINTS)
            .flat_map(|at| {
                start
                    .iter()
                    .zip(step)
                    .map(move |(x, step)| x + place(at, POINTS) * step)
            })
            .collect();
        *forces += POINTS as u64;
        let energy = pes.try_evaluate(&points, POINTS, start.len(), 0)?.energy;
        let middle = energy.get(POINTS / 2).copied().unwrap_or(f64::NAN);
        if energy.len() != POINTS || !middle.is_finite() {
            return Err(SiError::runtime(
                "the surface returned no energies along a mode",
            ));
        }
        // Far out a surface can fail or fall without end. Neither may take the start.
        let exponent = |at: usize| {
            let value = beta * (energy[at] - middle);
            if value.is_finite() {
                value.max(-50.0)
            } else {
                1e3
            }
        };
        let mut sum = 0.0;
        let grid: Vec<f64> = (0..GRID)
            .map(|at| {
                let along = at as f64 * (POINTS - 1) as f64 / (GRID - 1) as f64;
                let left = (along as usize).min(POINTS - 2);
                let part = along - left as f64;
                sum += rgsafemath_core::exp_certified(
                    -(1.0 - part) * exponent(left) - part * exponent(left + 1),
                );
                sum
            })
            .collect();
        Ok(numbers
            .iter()
            .map(|number| {
                let wanted = number * sum;
                let above = grid.partition_point(|sum| *sum < wanted).clamp(1, GRID - 1);
                let (low, high) = (grid[above - 1], grid[above]);
                let part = if high > low {
                    ((wanted - low) / (high - low)).max(0.0)
                } else {
                    0.0
                };
                place(above - 1, GRID) + part * (place(above, GRID) - place(above - 1, GRID))
            })
            .collect())
    }
}

fn gradients<P: Pes>(
    pes: &mut P,
    x: &[f64],
    d: usize,
    forces: &mut u64,
) -> Result<Vec<f64>, SiError> {
    *forces += (x.len() / d) as u64;
    (pes.try_evaluate(x, x.len() / d, d, 1)?.gradient)
        .filter(|gradient| {
            gradient.len() == x.len() && gradient.iter().all(|value| value.is_finite())
        })
        .ok_or_else(|| SiError::runtime("the surface returned no finite gradient on a trajectory"))
}

/// Smallest curvature, mass-weighted, of the light atom at right angles to the line
/// between its two contacts. The modes have no motion of the whole molecule. In a bent
/// molecule one way across the line can be the turn about it, which costs nothing and
/// leads nowhere, so the energy counts only over the share of a way that is in the modes.
fn curvature_aside(
    x: &[f64],
    masses: &[f64],
    modes: &[(f64, Vec<f64>)],
    light: usize,
    contact: [usize; 2],
) -> f64 {
    let line = between(x, contact[0], contact[1]);
    let length = dot(line, line).sqrt();
    let line = line.map(|entry| entry / length);
    let thin = (0..3)
        .min_by(|a, b| line[*a].abs().total_cmp(&line[*b].abs()))
        .unwrap_or(0);
    let mut one: [f64; 3] = std::array::from_fn(|k| f64::from(k == thin) - line[thin] * line[k]);
    let length = dot(one, one).sqrt();
    one = one.map(|entry| entry / length);
    let two: [f64; 3] = std::array::from_fn(|k| {
        line[(k + 1) % 3] * one[(k + 2) % 3] - line[(k + 2) % 3] * one[(k + 1) % 3]
    });
    // For each mode its curvature and the parts of the light atom along the two ways.
    let parts: Vec<(f64, [f64; 2])> = (modes.iter())
        .map(|(value, step)| {
            let step = [step[3 * light], step[3 * light + 1], step[3 * light + 2]];
            let root = masses[3 * light].sqrt();
            (*value, [one, two].map(|way| root * dot(step, way)))
        })
        .collect();
    let sums = |of: &dyn Fn(f64) -> f64, [one, two]: [[f64; 2]; 2]| -> [f64; 3] {
        let sum = |a: [f64; 2], b: [f64; 2]| -> f64 {
            (parts.iter())
                .map(|(value, [p, q])| of(*value) * (p * a[0] + q * a[1]) * (p * b[0] + q * b[1]))
                .sum()
        };
        [sum(one, one), sum(two, two), sum(one, two)]
    };
    let (shares, ways) = both_axes(sums(&|_| 1.0, [[1.0, 0.0], [0.0, 1.0]]));
    match shares.map(|share| share > TURN) {
        [true, true] => {
            let unit = |at: usize| ways[at].map(|entry| entry / shares[at].sqrt());
            both_axes(sums(&|value| value, [unit(0), unit(1)])).0[0]
        }
        [false, true] => sums(&|value| value, [ways[1], ways[1]])[0] / shares[1],
        _ => 0.0,
    }
}

/// Eigenvalues of `[[a, c], [c, b]]`, the smaller one first, with their unit vectors.
fn both_axes([a, b, c]: [f64; 3]) -> ([f64; 2], [[f64; 2]; 2]) {
    let turn = 0.5 * rgsafemath_core::atan2_certified(2.0 * c, a - b);
    let (sine, cosine) = rgsafemath_core::sincos_certified(turn);
    let (middle, half) = (
        0.5 * (a + b),
        rgsafemath_core::hypot_certified(0.5 * (a - b), c),
    );
    (
        [middle - half, middle + half],
        [[-sine, cosine], [cosine, sine]],
    )
}

fn radius(symbol: &str) -> f64 {
    let number =
        usize::try_from(readcon_core::helpers::symbol_to_atomic_number(symbol)).unwrap_or(0);
    ANGSTROM_TO_BOHR
        * number
            .checked_sub(1)
            .and_then(|at| RADII.get(at))
            .copied()
            .unwrap_or(1.5)
}

fn between(x: &[f64], from: usize, to: usize) -> [f64; 3] {
    std::array::from_fn(|k| x[3 * to + k] - x[3 * from + k])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn distance(x: &[f64], a: usize, b: usize) -> f64 {
    let line = between(x, a, b);
    dot(line, line).sqrt()
}

/// `count` columns of one number between 0 and 1 for every start. Beyond the tested
/// points each column has one number in every interval of `1/STARTS`, in random order.
fn uniform_numbers(count: usize) -> Vec<Vec<f64>> {
    if count == 3 {
        let unit = (1u32 << 30) as f64;
        return (0..3)
            .map(|column| {
                POINTS
                    .iter()
                    .map(|row| f64::from(row[column]) / unit)
                    .collect()
            })
            .collect();
    }
    let mut state = 0u64;
    let mut random = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..count)
        .map(|_| {
            let mut order: Vec<usize> = (0..STARTS).collect();
            for last in (1..STARTS).rev() {
                order.swap(last, (random() * (last + 1) as f64) as usize);
            }
            (order.into_iter())
                .map(|at| ((at as f64 + random()) / STARTS as f64).clamp(1e-9, 1.0 - 1e-9))
                .collect()
        })
        .collect()
}

/// The number that a normal variable is below with the chance `below`.
fn normal(below: f64) -> f64 {
    let tail = below.min(1.0 - below);
    let (mut low, mut high) = (0.0, 40.0);
    for _ in 0..60 {
        let y: f64 = 0.5 * (low + high);
        if 0.5 * rgsafemath_core::exp_certified(-0.5 * y * y) * erfcx(y / std::f64::consts::SQRT_2)
            > tail
        {
            low = y;
        } else {
            high = y;
        }
    }
    if below < 0.5 {
        -low
    } else {
        low
    }
}

#[cfg(test)]
mod tests {
    use super::super::{execute, free_coordinates, run_generic, WorkflowCommand};
    use super::*;
    use crate::cbe::saddle_modes;
    use crate::held::FreeSurface;
    use crate::pes::PesDeriv;
    use crate::spectral::ExternalMotion;

    const AMU: f64 = 1_822.888_486_209;

    /// Three atoms on a London-Eyring-Polanyi-Sato surface. The pairs are 01, 12, 02.
    #[derive(Clone, Copy)]
    struct Leps {
        depth: [f64; 3],
        width: [f64; 3],
        length: [f64; 3],
        sato: [f64; 3],
        masses: [f64; 3],
        /// Places on the x axis in ångström.
        saddle: [f64; 3],
        /// The surface takes only the x of the atoms.
        ignores_aside: bool,
        calls: u64,
    }

    /// Its rates miss the exact ones by up to 2.
    const MANY_RETURNS: Leps = Leps {
        depth: [
            0.17052307202219583,
            0.17683990708163927,
            0.09187262840258216,
        ],
        width: [0.889086591419325, 1.072998207615711, 0.829901227679557],
        length: [1.6284322397220503, 1.4446022445786375, 1.6197414004807507],
        sato: [
            -0.050517227802678866,
            0.12465365904534026,
            -0.18080521518887407,
        ],
        masses: [35.45, 1.008, 14.0],
        saddle: [48.83652930920994, 50.0, 50.95821240763875],
        ignores_aside: false,
        calls: 0,
    };
    const NO_RETURNS: Leps = Leps {
        depth: [
            0.17266018775707556,
            0.17975055053978256,
            0.15171641604332392,
        ],
        width: [0.9023811938410025, 0.9002686600789682, 1.1312329421756049],
        length: [1.7409396379770363, 1.38608154362745, 1.8495054524279806],
        sato: [
            -0.04128503761769764,
            -0.13865436844070705,
            0.1350085119974999,
        ],
        masses: [14.0, 2.014, 14.0],
        saddle: [48.84885616905712, 50.0, 51.09291420451996],
        ignores_aside: false,
        calls: 0,
    };

    impl Leps {
        fn geometry(&self, on_a_line: bool) -> Geometry {
            let coordinates = self.saddle.map(|x| [x, 50.0, 50.0]).concat();
            Geometry {
                symbols: ["N", "H", "O"].map(String::from).to_vec(),
                coordinates_bohr: coordinates.iter().map(|x| x * ANGSTROM_TO_BOHR).collect(),
                masses_au: self
                    .masses
                    .iter()
                    .flat_map(|mass| [mass * AMU; 3])
                    .collect(),
                cell_angstrom: [0.0; 9],
                periodic_axes: [false; 3],
                fixed: [false, on_a_line, on_a_line].repeat(3),
            }
        }

        fn at(&self, x: &[f64]) -> (f64, Vec<f64>) {
            const PAIRS: [(usize, usize); 3] = [(0, 1), (1, 2), (0, 2)];
            let mut x = x.to_vec();
            if self.ignores_aside {
                (0..9).filter(|k| k % 3 > 0).for_each(|k| x[k] = 0.0);
            }
            let (mut sum, mut j, mut dq, mut dj) = (0.0, [0.0; 3], [0.0; 3], [0.0; 3]);
            for (k, (a, b)) in PAIRS.into_iter().enumerate() {
                let (depth, width) = (self.depth[k], self.width[k]);
                let e = (-width * (distance(&x, a, b) - self.length[k])).exp();
                let bound = [
                    depth * (e * e - 2.0 * e),
                    -width * depth * 2.0 * (e * e - e),
                ];
                let free = [
                    0.5 * depth * (e * e + 2.0 * e),
                    -width * depth * (e * e + e),
                ];
                let (plus, minus) = (1.0 + self.sato[k], 1.0 - self.sato[k]);
                sum += 0.5 * (bound[0] * plus + free[0] * minus) / plus;
                j[k] = 0.5 * (bound[0] * plus - free[0] * minus) / plus;
                dq[k] = 0.5 * (bound[1] * plus + free[1] * minus) / plus;
                dj[k] = 0.5 * (bound[1] * plus - free[1] * minus) / plus;
            }
            let squares: f64 = (0..3).map(|k| (j[k] - j[(k + 1) % 3]).powi(2)).sum();
            let root = (0.5 * squares).sqrt();
            let mut gradient = vec![0.0; 9];
            for (k, (a, b)) in PAIRS.into_iter().enumerate() {
                let slope = (2.0 * j[k] - j[(k + 1) % 3] - j[(k + 2) % 3]) / (2.0 * root) * dj[k];
                let pull = (dq[k] - slope) / distance(&x, a, b);
                for (axis, line) in between(&x, a, b).into_iter().enumerate() {
                    gradient[3 * b + axis] += pull * line;
                    gradient[3 * a + axis] -= pull * line;
                }
            }
            (sum - root, gradient)
        }

        /// The rows of `rate` at `temperatures`, and the gradients that they took.
        fn rows(mut self, line: bool, temperatures: &[f64], extra: &str) -> (Vec<RateRecord>, u64) {
            let geometry = self.geometry(line);
            let energy = self.at(&geometry.coordinates_bohr).0;
            let rows = rows(&mut self, &geometry, energy, temperatures, extra);
            (rows, self.calls)
        }

        fn hop(mut self, line: bool) -> Option<Hop> {
            let geometry = self.geometry(line);
            let system: super::super::SystemConfig =
                toml::from_str("name = \"three atoms\"\nmolecule = true").expect("system");
            let free = free_coordinates(&system, &geometry);
            let modes = match &free {
                Some(free) => saddle_modes(
                    &mut FreeSurface {
                        surface: &mut self,
                        free,
                    },
                    free.start(),
                    free.masses(),
                    ExternalMotion::None,
                ),
                None => saddle_modes(
                    &mut self,
                    &geometry.coordinates_bohr,
                    &geometry.masses_au,
                    ExternalMotion::Molecule { linear: true },
                ),
            };
            Hop::find(&geometry, free.as_ref(), &modes.expect("modes"))
        }
    }

    fn rows<P: Pes + Send>(
        pes: &mut P,
        geometry: &Geometry,
        energy: f64,
        temperatures: &[f64],
        extra: &str,
    ) -> Vec<RateRecord> {
        let config: WorkflowConfig = toml::from_str(&format!(
            "temperatures = {temperatures:?}\nbend_integral = false\n{extra}\n[system]\n\
             name = \"three atoms\"\nmolecule = true\n[pes]\nkind = \"cbe\"\nlibrary = \"not opened\""
        ))
        .expect("config");
        let analytic: WorkflowConfig = toml::from_str(
            "temperatures = [300.0]\n[system]\nname = \"none\"\n[pes]\nkind = \"proton\"",
        )
        .expect("config");
        let mut report = execute(&analytic, WorkflowCommand::Rate).expect("report");
        report.results.clear();
        run_generic(
            &config,
            WorkflowCommand::Rate,
            geometry,
            energy,
            pes,
            &mut report,
        );
        report.results
    }

    /// Atoms in a plane, the second one the light atom between the first and the third. A
    /// barrier in the difference of its two distances, and springs in their sum and between
    /// all others. The places are the saddle.
    struct Bent {
        symbols: Vec<&'static str>,
        masses: Vec<f64>,
        /// In bohr.
        places: Vec<[f64; 2]>,
    }

    impl Bent {
        /// Carbon and oxygen `angle` degrees apart, seen from the hydrogen atom.
        fn at_angle(angle: f64) -> Self {
            let (sine, cosine) = (0.5 * angle.to_radians()).sin_cos();
            Self {
                symbols: vec!["C", "H", "O"],
                masses: vec![12.0, 1.008, 15.995],
                places: vec![
                    [-2.4 * sine, 2.4 * cosine],
                    [0.0; 2],
                    [2.4 * sine, 2.4 * cosine],
                ],
            }
        }

        fn geometry(&self) -> Geometry {
            Geometry {
                symbols: self.symbols.iter().map(ToString::to_string).collect(),
                coordinates_bohr: self
                    .places
                    .iter()
                    .flat_map(|[x, y]| [*x, *y, 0.0])
                    .collect(),
                masses_au: self
                    .masses
                    .iter()
                    .flat_map(|mass| [mass * AMU; 3])
                    .collect(),
                cell_angstrom: [0.0; 9],
                periodic_axes: [false; 3],
                fixed: vec![false; 3 * self.masses.len()],
            }
        }

        fn at(&self, x: &[f64]) -> (f64, Vec<f64>) {
            const HEIGHT: f64 = 0.02;
            const WIDTH: f64 = 0.9;
            let atoms = self.masses.len();
            let start = self.geometry().coordinates_bohr;
            let mut gradient = vec![0.0; x.len()];
            let mut pull = |a: usize, b: usize, slope: f64| {
                let length = distance(x, a, b);
                for (axis, line) in between(x, a, b).into_iter().enumerate() {
                    gradient[3 * b + axis] += slope * line / length;
                    gradient[3 * a + axis] -= slope * line / length;
                }
            };
            let [left, right] = [0, 2].map(|end| distance(x, 1, end) - distance(&start, 1, end));
            let (hop, sum) = (left - right, left + right);
            let bump = HEIGHT * (-0.5 * (hop / WIDTH).powi(2)).exp();
            let slope = -bump * hop / WIDTH.powi(2);
            pull(1, 0, 0.3 * sum + slope);
            pull(1, 2, 0.3 * sum - slope);
            let mut energy = bump + 0.15 * sum * sum;
            for (a, b) in (0..atoms).flat_map(|a| (a + 1..atoms).map(move |b| (a, b))) {
                if a != 1 && b != 1 || b > 2 {
                    let off = distance(x, a, b) - distance(&start, a, b);
                    energy += 0.05 * off * off;
                    pull(a, b, 0.1 * off);
                }
            }
            (energy, gradient)
        }

        fn hop(mut self) -> Hop {
            let geometry = self.geometry();
            let modes = saddle_modes(
                &mut self,
                &geometry.coordinates_bohr,
                &geometry.masses_au,
                ExternalMotion::Molecule { linear: false },
            );
            Hop::find(&geometry, None, &modes.expect("modes")).expect("a hop")
        }
    }

    impl Pes for Bent {
        fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let (energy, gradient): (Vec<_>, Vec<_>) =
                xs.chunks_exact(n_dof).map(|x| self.at(x)).unzip();
            PesDeriv {
                energy,
                gradient: (deriv > 0).then(|| gradient.concat()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(product(|x| self.at(x).1, x, v))
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    fn product(gradient: impl Fn(&[f64]) -> Vec<f64>, x: &[f64], v: &[f64]) -> Vec<f64> {
        let step = 5.0e-3 / v.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut out = vec![0.0; x.len()];
        for (at, weight) in [(1.0, 8.0), (-1.0, -8.0), (2.0, -1.0), (-2.0, 1.0)] {
            let moved: Vec<f64> = x.iter().zip(v).map(|(x, v)| x + at * step * v).collect();
            for (out, g) in out.iter_mut().zip(gradient(&moved)) {
                *out += weight * g / (12.0 * step);
            }
        }
        out
    }

    impl Pes for Leps {
        fn evaluate(&mut self, xs: &[f64], n: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            self.calls += n as u64;
            let (energy, gradient): (Vec<_>, Vec<_>) =
                xs.chunks_exact(n_dof).map(|x| self.at(x)).unzip();
            PesDeriv {
                energy,
                gradient: (deriv > 0).then(|| gradient.concat()),
                hessian: None,
            }
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(product(|x| self.at(x).1, x, v))
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }
    }

    #[test]
    fn an_atom_that_crosses_the_line_of_two_heavy_atoms_does_not_hop_between_them() {
        let geometry = NO_RETURNS.geometry(false);
        let found = |degrees: f64| {
            let (sine, cosine) = degrees.to_radians().sin_cos();
            let mut mode = vec![0.0; 9];
            (mode[3], mode[4]) = (cosine, sine);
            let saddle = SaddleModes {
                mode: mode.clone(),
                values: vec![-1e-4],
                vectors: vec![mode],
                products: 0,
                enclosure: None,
            };
            Hop::find(&geometry, None, &saddle).is_some()
        };
        assert!(found(0.0) && found(40.0) && found(140.0));
        assert!(!found(50.0) && !found(90.0));
    }

    /// The exact `ln κ` is 1.274 and 0.465, from scattering on this surface.
    #[test]
    fn a_rate_on_a_line_between_heavy_ends_is_uncertain_without_a_call() {
        let (rows, calls) = MANY_RETURNS.rows(true, &[378.416, 530.705], "");
        for row in &rows {
            assert_eq!(row.status, UNCERTAIN, "{:?}", row.refusal);
            let warning = row.warning.as_deref().expect("a reason");
            for part in [
                "H1 hops between two heavy ends, N0 and O2",
                "cannot move aside",
            ] {
                assert!(warning.contains(part), "{warning}");
            }
            assert!(row.heavy_ends.as_ref().is_some_and(|ends| ends.on_a_line));
        }
        let (again, more) =
            MANY_RETURNS.rows(true, &[378.416, 530.705], "returns_by_trajectories = true");
        let returns: Vec<Returns> = (again.iter())
            .map(|row| {
                row.heavy_ends
                    .clone()
                    .and_then(|ends| ends.returns)
                    .expect("counted")
            })
            .collect();
        assert_eq!(
            more - calls,
            returns.iter().map(|own| own.forces).sum::<u64>()
        );
        for ((row, without), returns) in again.iter().zip(&rows).zip(&returns) {
            assert_eq!(row.status, UNCERTAIN);
            assert!(
                returns.share.expect("share") < SMALLEST_SHARE,
                "{returns:?}"
            );
            let bars = [row, without].map(|row| row.recommended.as_ref().and_then(|best| best.bar));
            assert_eq!(bars[0], bars[1]);
            let total = |row: &RateRecord| row.total_evaluations.expect("counts").forces;
            assert_eq!(total(row) - total(without), returns.forces);
        }
    }

    #[test]
    fn few_returns_go_into_the_bar_of_an_ok_rate() {
        // The first two rows share the trajectories at the crossover temperature.
        let known = [(279.158, 3.877), (309.067, 2.904), (473.571, 0.943)];
        let temperatures = known.map(|(temperature, _)| temperature);
        // With the first order, no other rule marks a row.
        let ends = "[[anharmonic.reactants]]\nname = \"N\"\natoms = [0]\n\
                    [[anharmonic.reactants]]\nname = \"DO\"\natoms = [1, 2]";
        let counted = format!("returns_by_trajectories = true\n{ends}");
        let (rows, _) = NO_RETURNS.rows(true, &temperatures, &counted);
        let (plain, _) = NO_RETURNS.rows(true, &temperatures, ends);
        for (((row, plain), (_, exact)), new) in
            rows.iter().zip(&plain).zip(known).zip([true, false, true])
        {
            assert_eq!(row.status, "ok", "{:?}", row.warning);
            assert_eq!(plain.status, UNCERTAIN);
            let returns = row
                .heavy_ends
                .clone()
                .and_then(|ends| ends.returns)
                .expect("counted");
            assert_eq!(returns.forces > 0, new);
            let bar = |row: &RateRecord| {
                row.recommended
                    .as_ref()
                    .and_then(|best| best.bar)
                    .expect("bar")
            };
            assert!((bar(row) - bar(plain) - returns.bar.expect("bar")).abs() < 1e-12);
            let best = row.recommended.as_ref().expect("rate").ln_kappa;
            assert!((best - exact).abs() < bar(row), "{best} {exact}");
        }
    }

    #[test]
    fn a_molecule_in_space_keeps_its_status_and_is_warned_about() {
        let (rows, _) = NO_RETURNS.rows(false, &[473.571], "");
        let row = &rows[0];
        assert_eq!(row.status, "ok", "{:?} {:?}", row.warning, row.refusal);
        let warning = row.warning.as_deref().expect("a warning");
        assert!(warning.contains("two heavy ends, N0 and O2"), "{warning}");
        assert!(warning.contains("OH + CH4"), "{warning}");
        assert!(!warning.contains("uncertain: the light"), "{warning}");
    }

    #[test]
    fn a_bent_molecule_is_in_space() {
        let mut bent = Bent::at_angle(160.0);
        let geometry = bent.geometry();
        let energy = bent.at(&geometry.coordinates_bohr).0;
        let found = rows(&mut bent, &geometry, energy, &[700.0], "");
        let row = &found[0];
        assert_eq!(row.status, "ok", "{:?} {:?}", row.warning, row.refusal);
        assert!(row.heavy_ends.as_ref().is_some_and(|ends| !ends.on_a_line));
        let warning = row.warning.as_deref().expect("a warning");
        for part in [
            "H1 hops between two heavy ends, C0 and O2",
            "neither this rate nor its bar has that",
            "How far off that makes this rate is not known",
        ] {
            assert!(warning.contains(part), "{warning}");
        }
        assert!(!warning.contains("cannot move aside"), "{warning}");
    }

    #[test]
    fn the_turn_of_a_whole_molecule_is_no_move_aside() {
        for angle in [120.0, 160.0, 179.0] {
            assert!(!Bent::at_angle(angle).hop().on_a_line, "{angle}");
        }
        // One more heavy atom on the line of the two ends, and the light atom beside it.
        let mut longer = Bent::at_angle(160.0);
        longer.symbols.push("N");
        longer.masses.push(14.003);
        let [x, y] = longer.places[2];
        longer.places.push([x + 2.6, y]);
        let hop = longer.hop();
        assert_eq!(hop.ends, [vec![0], vec![2, 3]]);
        assert!(!hop.on_a_line);
    }

    #[test]
    fn returns_in_space_are_reported_and_change_nothing() {
        let heavier = Leps {
            masses: [127.0, 1.008, 127.0],
            ..MANY_RETURNS
        };
        for (atoms, temperature, many) in [(MANY_RETURNS, 530.705, false), (heavier, 700.0, true)] {
            let (plain, _) = atoms.rows(false, &[temperature], "");
            let (counted, _) = atoms.rows(false, &[temperature], "returns_by_trajectories = true");
            let (plain, counted) = (&plain[0], &counted[0]);
            let returns = (counted.heavy_ends.clone())
                .and_then(|ends| ends.returns)
                .expect("counted");
            let share = returns.share.expect("share");
            assert!(share < 1.0 && (share < SMALLEST_SHARE) == many, "{share}");
            assert_eq!(returns.bar, None);
            assert_eq!(plain.status, "ok", "{:?}", plain.warning);
            assert_eq!(counted.status, "ok", "{:?}", counted.warning);
            let bar = |row: &RateRecord| row.recommended.as_ref().and_then(|best| best.bar);
            assert_eq!(bar(plain), bar(counted));
            let warning = counted.warning.as_deref().expect("a warning");
            assert!(warning.contains("of 100 came back, which"), "{warning}");
        }
    }

    #[test]
    fn what_cannot_move_aside_or_is_not_felt_is_a_line() {
        assert!(MANY_RETURNS.hop(true).expect("a hop").on_a_line);
        assert!(!MANY_RETURNS.hop(false).expect("a hop").on_a_line);
        let blind = Leps {
            ignores_aside: true,
            ..MANY_RETURNS
        };
        assert!(blind.hop(false).expect("a hop").on_a_line);
        // Two of three directions are free: a plane.
        let geometry = MANY_RETURNS.geometry(false);
        let hop = |fixed: usize| {
            let mut geometry = geometry.clone();
            geometry.fixed[fixed] = true;
            let modes = SaddleModes {
                mode: Vec::new(),
                values: vec![-1.0, 1.0, 1.0],
                vectors: [3, 4, 5]
                    .map(|dof| (0..9).map(|k| f64::from(k == dof)).collect())
                    .to_vec(),
                products: 0,
                enclosure: None,
            };
            Hop::find(&geometry, None, &modes).expect("a hop").on_a_line
        };
        assert!(hop(5));
        assert!(!hop(0));
    }

    #[test]
    fn a_light_end_is_not_heavy() {
        for (masses, found) in [
            ([1.008, 1.008, 1.008], false),
            ([14.0, 1.008, 1.008], false),
        ] {
            let light = Leps {
                masses,
                ..MANY_RETURNS
            };
            assert_eq!(light.hop(true).is_some(), found, "{masses:?}");
        }
        let angle = MANY_RETURNS.hop(true).expect("a hop").angle;
        assert!((angle - 17.75).abs() < 0.01, "{angle}");
    }

    /// The saddle of OH + CH4 with the hydrogen atom between carbon and oxygen.
    #[test]
    fn the_ends_are_whole_molecules() {
        let atoms = [
            ("H", 1.007_825, [-0.0021, 0.0, 1.2346]),
            ("C", 12.0, [0.0047, 0.0, -0.0667]),
            ("H", 1.007_825, [0.5287, 0.9033, -0.3873]),
            ("H", 1.007_825, [-1.0348, 0.0, -0.4022]),
            ("H", 1.007_825, [0.5287, -0.9033, -0.3873]),
            ("O", 15.994_915, [-0.0058, 0.0, 2.5993]),
            ("H", 1.007_825, [-0.9450, 0.0, 2.8440]),
        ];
        let geometry = |last: [f64; 3]| Geometry {
            symbols: atoms.iter().map(|atom| atom.0.to_string()).collect(),
            coordinates_bohr: (atoms.iter().take(6).flat_map(|atom| atom.2).chain(last))
                .map(|x| x * ANGSTROM_TO_BOHR)
                .collect(),
            masses_au: atoms.iter().flat_map(|atom| [atom.1 * AMU; 3]).collect(),
            cell_angstrom: [0.0; 9],
            periodic_axes: [false; 3],
            fixed: vec![false; 21],
        };
        let unit = |dof: usize| (0..21).map(|k| f64::from(k == dof)).collect::<Vec<f64>>();
        let modes = SaddleModes {
            mode: Vec::new(),
            values: vec![-1.0, 1.0, 1.0],
            vectors: vec![unit(2), unit(0), unit(1)],
            products: 0,
            enclosure: None,
        };
        let hop = Hop::find(&geometry(atoms[6].2), None, &modes).expect("a hop");
        assert_eq!((hop.light, &hop.ends), (0, &[vec![1, 2, 3, 4], vec![5, 6]]));
        assert!((hop.angle - 19.8).abs() < 0.1, "{}", hop.angle);
        assert!(!hop.on_a_line);
        // A bond from one end to the other makes one molecule of them, which cannot part.
        let mut bridged = geometry([-1.65, 0.0, 1.2]);
        bridged.symbols[6] = "Cl".to_string();
        assert!(Hop::find(&bridged, None, &modes).is_none());
    }

    #[test]
    fn the_starts_are_normal_numbers_in_equal_parts() {
        for (below, value) in [(0.975, 1.959_963_985), (0.5, 0.0), (1e-6, -4.753_424_309)] {
            assert!((normal(below) - value).abs() < 1e-8, "{}", normal(below));
        }
        for column in uniform_numbers(3).into_iter().chain(uniform_numbers(9)) {
            let parts: BTreeSet<usize> = column
                .iter()
                .map(|number| (number * STARTS as f64) as usize)
                .collect();
            assert_eq!(parts.len(), STARTS);
        }
    }
}
