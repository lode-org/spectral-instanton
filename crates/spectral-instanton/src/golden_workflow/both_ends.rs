//! A surface of the reactant through its minimum and the crossing point.
//!
//! Files give the reactant to second order at its minimum and at the crossing point. The quadratic
//! surface around the crossing point is right for the hop, but a well that gets steeper or softer
//! on the way has another turning point, another action and other levels than it. So the energy, the
//! slope and the second derivatives of both ends are put into one surface. It is the harmonic one of
//! the minimum with one polynomial of the fifth order along each direction in which the second
//! derivatives of the ends differ, and a term for what these leave.
//!
//! The files leave open where on the way the second derivatives across it change. This surface
//! changes them with a smooth step and a second one linearly, and the distance of both rates is a
//! part of the error. The bends of a straight molecule whose bond breaks are such a case. The
//! free energy of such vibrations also changes along the way and pulls on it, which steepest
//! descent does not see. An estimate of this is in the error too.
//!
//! Nothing in the files says how the well goes on behind the minimum. The levels of a direction are
//! those of a well that is its own mirror image, and of one that has the opposite change behind the
//! minimum, as a Morse well has. The mean of both corrects the partition function, and half of
//! their distance is a part of the error.
//!
//! All limits here are chosen and not derived. They were set on 736 models of three and four atoms
//! with a known rate, and then tested on 144 others.

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};

use crate::error::SiError;
use crate::linalg;

/// Largest sum of what the ends miss of each other, in `k_B T`, with which they count as one
/// harmonic surface.
const SAME: f64 = 0.01;
/// Largest energy, in `k_B T`, by which directions that get softer are below the harmonic surface
/// at the crossing point, and largest fall of their curvature times half the squared width. Beyond
/// either one the surface between the ends is not known well enough.
const SOFTER: f64 = 0.2;
const SOFTER_WIDTH: f64 = 0.3;
/// Share of the slope that the mean of both curvatures leaves, in the error.
const SHARE_OF_SLOPE: f64 = 0.02;
/// Share of the correction of the partition function, in the error.
const SHARE_OF_LEVELS: f64 = 0.25;
/// Largest error by the way between the ends in a rate that is `ok`.
pub(super) const LARGEST_BETWEEN: f64 = 0.30;
/// Distances of the ends along a direction, in its width, below which it has less of a polynomial.
const NEAR: f64 = 0.3;
/// A polynomial goes on behind the minimum as long as the curvature stays above this share.
const BEHIND: f64 = 0.25;
/// The same share of the curvature at the crossing point for the way behind it.
const BEYOND: f64 = 0.5;
/// Steps for these ends, and the farthest ones, in the way between the ends.
const STEP: f64 = 0.01;
const FARTHEST: [f64; 2] = [3.0, 1.2];
/// The same for the polynomial along the straight way.
const STEP_OF_LINE: f64 = 0.005;
/// Largest curvature downwards beyond the crossing point over that of the minimum.
const DOWNWARDS: f64 = 0.8;
/// Largest curvature that the opposite change takes away behind the minimum.
const TURNED: f64 = 0.75;
/// Way behind each end, over that between them, on which a linear change comes to its end.
const FADES: f64 = 0.1;
/// Points for the levels of a well, for a grid of [`GRID`] widths to either side, and most of them.
const POINTS: f64 = 150.0;
const GRID: f64 = 9.0;
const MOST_POINTS: usize = 500;
/// Highest level in `k_B T` whose waves the points have to follow.
const HIGHEST: f64 = 60.0;
/// Points of an integral over a well whose levels are close to each other, in place of a grid.
const POINTS_OF_INTEGRAL: usize = 4001;

/// A row-major form of `y`.
fn form(matrix: &[f64], y: &[f64]) -> Vec<f64> {
    let rows = matrix.chunks_exact(y.len());
    rows.map(|row| exact_dot_f64(row, y)).collect()
}

fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

fn scaled(a: &[f64], by: f64) -> Vec<f64> {
    a.iter().map(|a| by * a).collect()
}

/// Value, slope and second derivative of a polynomial.
fn along<const N: usize>(coefficients: &[f64; N], t: f64) -> [f64; 3] {
    let [value, slope, half] = (coefficients.iter().rev())
        .fold([0.0; 3], |[value, slope, half], c| {
            [value * t + c, slope * t + value, half * t + slope]
        });
    [value, slope, 2.0 * half]
}

/// A polynomial that goes on with one curvature behind each of its ends.
#[derive(Clone, Copy, Debug)]
struct Piece {
    coefficients: [f64; 6],
    ends: [f64; 2],
    curvatures: [f64; 2],
}

impl Piece {
    fn at(&self, t: f64) -> [f64; 3] {
        let end = t.clamp(self.ends[0], self.ends[1]);
        let at_end = along(&self.coefficients, end);
        if t == end {
            return at_end;
        }
        let ([value, slope, _], way) = (at_end, t - end);
        let curvature = self.curvatures[usize::from(way > 0.0)];
        [
            value + way * (slope + 0.5 * curvature * way),
            slope + curvature * way,
            curvature,
        ]
    }
}

/// The farthest of the `steps` from `start` until which `holds`.
fn until(start: f64, step: f64, farthest: f64, holds: impl Fn(f64) -> bool) -> f64 {
    let place = |k: i32| start + f64::from(k) * step;
    let is_inside = |k: i32| (place(k) - start).abs() < (farthest - start).abs();
    let last = (0..).find(|k| !is_inside(*k) || !holds(place(k + 1)));
    place(last.unwrap_or(0))
}

/// A direction in which the second derivatives of the ends differ, in units of the way between
/// them along it.
#[derive(Clone, Debug)]
struct Well {
    unit: Vec<f64>,
    /// The way from the minimum to the crossing point.
    way: f64,
    /// Curvature of the harmonic surface of the minimum along it when all other coordinates relax.
    stiffness: f64,
    /// Squared thermal width at the minimum.
    width: f64,
    /// Second derivative at the crossing point beyond that at the minimum.
    change: f64,
    /// Share of a polynomial that it has.
    weight: f64,
    /// Slope at the crossing point beyond that of the harmonic surface.
    slope: f64,
    /// The energy there that slope and curvature say it is beyond the harmonic surface.
    energy: f64,
    added: Piece,
}

impl Well {
    /// The curvature of the harmonic surface over the whole way.
    fn curvature(&self) -> f64 {
        self.stiffness * self.way * self.way
    }

    /// The polynomial with the `energy` at the crossing point.
    fn with_energy(self, energy: f64) -> Self {
        let slope = self.weight * self.slope * self.way;
        let bend = self.weight * self.change * self.way * self.way;
        let coefficients = [
            0.0,
            0.0,
            0.0,
            10.0 * energy - 4.0 * slope + 0.5 * bend,
            -15.0 * energy + 7.0 * slope - bend,
            6.0 * energy - 3.0 * slope + 0.5 * bend,
        ];
        let own = self.curvature();
        let bends = |t: f64| along(&coefficients, t)[2];
        let widths = 6.0 * self.width.sqrt() / self.way.abs();
        let first = until(0.0, -STEP, -FARTHEST[0].min(widths), |t| {
            own + bends(t) > BEHIND * own
        });
        let at_crossing = (own + bend).max(0.2 * own);
        let last = until(1.0, STEP, FARTHEST[1], |t| {
            own + bends(t) > BEYOND * at_crossing
        });
        let beyond = match last > 1.0 {
            true => bends(last).max(-DOWNWARDS * own),
            false => bends(last),
        };
        let added = Piece {
            coefficients,
            ends: [first, last],
            curvatures: [bends(first), beyond],
        };
        Self { added, ..self }
    }

    /// `ln` of the partition function over that of the harmonic surface, for the mirror image
    /// behind the minimum and for the opposite change there.
    fn log_levels(&self, beta: f64) -> Result<[f64; 2], SiError> {
        let largest = (self.added.coefficients.iter()).fold(0.0_f64, |most, c| most.max(c.abs()));
        if largest * beta < 1e-6 {
            return Ok([0.0; 2]);
        }
        let own = self.curvature();
        let last = self.added.ends[1];
        let bends = |t: f64| along(&self.added.coefficients, t)[2];
        let front = Piece {
            ends: [0.0, last],
            curvatures: [0.0, bends(last).max(-DOWNWARDS * own)],
            ..self.added
        };
        let width = thermal_width(self.stiffness, beta).sqrt() / self.way.abs();
        let farthest = FARTHEST[0].min(8.0 * width) + STEP;
        // The opposite change is not steeper than what leaves a well.
        let cap = (0..400)
            .map(|k| farthest * f64::from(k) / 399.0)
            .find(|t| bends(t.min(last)) > TURNED * own)
            .map_or(last, |t| t.min(last));
        let turned = Piece {
            ends: [0.0, cap],
            curvatures: [0.0, bends(cap).min(TURNED * own)],
            ..self.added
        };
        let sides: [(Piece, f64); 2] = [(front, 1.0), (turned, -1.0)];
        let mut found = [0.0; 2];
        for (found, (behind, sign)) in found.iter_mut().zip(sides) {
            let energy = |t: f64| {
                let change = match t > 0.0 {
                    true => front.at(t)[0],
                    false => sign * behind.at(-t)[0],
                };
                0.5 * own * t * t + change
            };
            *found = log_over_harmonic(&energy, self.stiffness, beta, width, self.way.abs())?;
        }
        Ok(found)
    }
}

/// Thermal mean of the squared displacement of an oscillator with the mass 1.
fn thermal_width(curvature: f64, beta: f64) -> f64 {
    let frequency = curvature.max(1e-12).sqrt();
    0.5 / (frequency * (0.5 * beta * frequency).tanh())
}

/// `ln` of the partition function of a well over that of its harmonic surface with this curvature.
/// The well is a function of the displacement over `unit`, and `width` is its thermal one.
fn log_over_harmonic(
    energy: &dyn Fn(f64) -> f64,
    curvature: f64,
    beta: f64,
    width: f64,
    unit: f64,
) -> Result<f64, SiError> {
    let mut far = GRID * width;
    while energy(-far).min(energy(far)) * beta < 30.0 && far < 100.0 * width {
        far *= 1.25;
    }
    let waves = 2.0 * far * unit * (2.0 * HIGHEST / beta).sqrt() / std::f64::consts::PI;
    if waves > MOST_POINTS as f64 {
        return Ok(close_levels(
            energy,
            curvature * unit * unit,
            beta,
            far,
            unit,
        ));
    }
    let wanted = POINTS * (far / (GRID * width)).max(1.0);
    let n = (wanted as usize).min(MOST_POINTS).max(waves as usize);
    let step = 2.0 * far / (n - 1) as f64;
    let kinetic = 0.5 / (step * unit).powi(2);
    let mut matrix = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let apart = i.abs_diff(j);
            let sign = if apart % 2 == 0 { 2.0 } else { -2.0 };
            matrix[i * n + j] = match apart {
                0 => {
                    let own = energy(-far + i as f64 * step).min(90.0 / beta);
                    kinetic * std::f64::consts::PI.powi(2) / 3.0 + own
                }
                _ => kinetic * sign / (apart * apart) as f64,
            };
        }
    }
    let levels = linalg::eigvalsh(&matrix, n)?;
    let parts = levels.iter().map(|level| beta * level);
    let parts = parts.filter(|part| *part < 40.0);
    let sum = exact_sum_f64(&parts.map(|part| exp_certified(-part)).collect::<Vec<_>>());
    let half = 0.5 * beta * curvature.sqrt();
    // ln(2 sinh x) without its large part.
    let harmonic = half + ln_certified(1.0 - exp_certified(-2.0 * half));
    Ok(ln_certified(sum) + harmonic)
}

/// The reactant to second order at its minimum and at the crossing point, in the mass-weighted
/// internal coordinates of the crossing point. Energies count from the minimum.
#[derive(Clone, Debug)]
pub(super) struct Ends {
    /// The way from the minimum to the crossing point.
    pub way: Vec<f64>,
    pub energy: f64,
    /// At the crossing point.
    pub slope: Vec<f64>,
    /// Row-major, at the minimum and at the crossing point.
    pub hessians: [Vec<f64>; 2],
}

/// What the ends say about a rate at one temperature.
pub(super) struct Compared {
    wells: Vec<Well>,
    /// What their surface gives at the crossing point that no direction takes, see [`Rest`].
    rest: Rest,
    /// Sums over the directions that get softer, and over those that get steeper: energy that the
    /// harmonic surface misses at the crossing point, and change of the curvature times half the
    /// squared width, both in `k_B T`.
    softer: [f64; 2],
    steeper: [f64; 2],
    /// `-ln` of the partition function over the harmonic one.
    pub of_levels: f64,
    /// The part of the error that comes without the second surface.
    error: f64,
    /// See [`Between`].
    normal: Vec<f64>,
}

/// Slope and second derivatives at the crossing point that no polynomial has.
#[derive(Clone, Debug)]
struct Rest {
    slope: Vec<f64>,
    hessian: Vec<f64>,
}

impl Compared {
    /// Whether both ends belong to one harmonic surface.
    pub fn are_one_surface(&self) -> bool {
        exact_sum_f64(&[self.softer, self.steeper].concat()) < SAME
    }

    /// Whether the reactant gets softer by more than its ends can say.
    pub fn is_too_soft(&self) -> bool {
        let [energy, width] = self.softer;
        !(energy < SOFTER && width < SOFTER_WIDTH)
    }

    /// Whether more of it gets softer than steeper.
    pub fn is_softer(&self) -> bool {
        self.softer[0] + self.softer[1] > self.steeper[0] + self.steeper[1]
    }

    /// The error of `ln k` by the way between the ends, with the distance of the instantons on
    /// both surfaces.
    pub fn error(&self, between_surfaces: f64) -> f64 {
        self.error + between_surfaces.abs()
    }
}

impl Ends {
    /// The gradient of the part of the way that is gone. It is that of the change of the second
    /// derivatives when this is near the way. A change that is worth less than [`SAME`] along the
    /// way has only a share of it, because the direction of a vanishing one means nothing.
    fn normal(&self, beta: f64) -> Vec<f64> {
        let change = difference(&self.hessians[1], &self.hessians[0]);
        let pulled = form(&change, &self.way);
        let along = exact_dot_f64(&pulled, &self.way);
        let of_way = scaled(&self.way, 1.0 / exact_dot_f64(&self.way, &self.way));
        let sizes = blue_norm2(&pulled).max(1e-30) * blue_norm2(&self.way);
        if (along / sizes).abs() <= 0.5 {
            return of_way;
        }
        let share = (0.5 * beta * along.abs() / SAME).min(1.0);
        let parts = pulled.iter().zip(&of_way);
        parts
            .map(|(pulled, way)| share * pulled / along + (1.0 - share) * way)
            .collect()
    }

    /// `None` where the minimum has no harmonic surface in these coordinates.
    pub fn compare(&self, beta: f64) -> Result<Option<Compared>, SiError> {
        let n = self.way.len();
        let [minimum, crossing] = &self.hessians;
        let (curvatures, modes) = linalg::eigh(minimum, n)?;
        if !curvatures.iter().all(|curvature| *curvature > 0.0) {
            return Ok(None);
        }
        // The squared parts of a direction along the vibrations of the minimum, with a weight each.
        let over_modes = |unit: &[f64], weight: &dyn Fn(f64) -> f64| {
            let parts = curvatures.iter().enumerate().map(|(k, curvature)| {
                let mode: Vec<f64> = modes.iter().skip(k).step_by(n).copied().collect();
                exact_dot_f64(&mode, unit).powi(2) * weight(*curvature)
            });
            exact_sum_f64(&parts.collect::<Vec<_>>())
        };
        let left = difference(&self.slope, &form(minimum, &self.way));
        let (changes, directions) = linalg::eigh(&difference(crossing, minimum), n)?;
        let mut wells = Vec::with_capacity(n);
        for (k, change) in changes.into_iter().enumerate() {
            let unit: Vec<f64> = directions.iter().skip(k).step_by(n).copied().collect();
            let way = exact_dot_f64(&unit, &self.way);
            let way = if way.abs() < 1e-9 { 1e-9 } else { way };
            let slope = exact_dot_f64(&unit, &left);
            let width = over_modes(&unit, &|curvature| thermal_width(curvature, beta));
            let weight = (way * way / width / (NEAR * NEAR)).min(1.0);
            let (pull, bend) = (slope * way, change * way * way);
            wells.push(Well {
                stiffness: 1.0 / over_modes(&unit, &|curvature| 1.0 / curvature),
                energy: weight * ((3.0 * pull - bend) / 3.0 + (bend - 2.0 * pull) / 4.0),
                added: Piece {
                    coefficients: [0.0; 6],
                    ends: [0.0, 1.0],
                    curvatures: [0.0; 2],
                },
                unit,
                way,
                width,
                change,
                weight,
                slope,
            });
        }
        let sums = |is_own: &dyn Fn(f64) -> bool| {
            let own = || wells.iter().filter(|well| is_own(well.change));
            let energies: Vec<f64> = own().map(|well| beta * well.energy.abs()).collect();
            let widths: Vec<f64> = own()
                .map(|well| 0.5 * beta * well.change.abs() * well.width)
                .collect();
            [exact_sum_f64(&energies), exact_sum_f64(&widths)]
        };
        let (softer, steeper) = (sums(&|change| change < 0.0), sums(&|change| change > 0.0));
        let harmonic = 0.5 * exact_dot_f64(&form(minimum, &self.way), &self.way);
        let energies: Vec<f64> = wells.iter().map(|well| well.energy).collect();
        let open = self.energy - harmonic - exact_sum_f64(&energies);
        let size = energies.iter().map(|energy| energy.abs()).sum::<f64>();
        let size = size.max(1e-300);
        let wells: Vec<Well> = (wells.into_iter())
            .map(|well| {
                let energy = well.energy + open * well.energy.abs() / size;
                well.with_energy(energy)
            })
            .collect();
        let mut rest = Rest {
            slope: vec![0.0; n],
            hessian: vec![0.0; n * n],
        };
        for well in &wells {
            for i in 0..n {
                rest.slope[i] += (1.0 - well.weight) * well.slope * well.unit[i];
                for j in 0..n {
                    rest.hessian[i * n + j] +=
                        (1.0 - well.weight) * well.change * well.unit[i] * well.unit[j];
                }
            }
        }
        let levels: Vec<[f64; 2]> = (wells.iter())
            .map(|well| well.log_levels(beta))
            .collect::<Result<_, _>>()?;
        let of_levels = -0.5 * exact_sum_f64(&levels.concat());
        let apart = levels.iter().map(|[a, b]| 0.5 * (a - b).abs()).sum::<f64>();
        let sum: Vec<f64> = minimum.iter().zip(crossing).map(|(a, b)| a + b).collect();
        let of_mean = scaled(&form(&sum, &self.way), 0.5);
        let third = beta * blue_norm2(&difference(&self.slope, &of_mean)) * blue_norm2(&self.way);
        // The free energy of the vibrations that change without a way of their own is a force on
        // the way. This is the second order of a constant one in a harmonic well, an estimate and
        // no bound.
        let changed: Vec<f64> = minimum
            .iter()
            .zip(&rest.hessian)
            .map(|(a, b)| a + b)
            .collect();
        let free = [linalg::eigvalsh(&changed, n)?, curvatures.clone()];
        let [changed, own] = free.map(|curvatures| free_energy(&curvatures, beta));
        let pull = (changed - own).powi(2) / (4.0 * beta * harmonic).max(f64::MIN_POSITIVE);
        let error = apart + SHARE_OF_LEVELS * of_levels.abs() + SHARE_OF_SLOPE * third + pull;
        Ok(Some(Compared {
            wells,
            rest,
            softer,
            steeper,
            of_levels,
            error,
            normal: self.normal(beta),
        }))
    }

    /// The surface with one polynomial for each direction.
    pub fn by_directions(&self, compared: &Compared) -> Between {
        Between {
            way: self.way.clone(),
            normal: compared.normal.clone(),
            hessian: self.hessians[0].clone(),
            kind: Kind::Directions {
                wells: compared.wells.clone(),
                rest: compared.rest.clone(),
            },
        }
    }

    /// Another surface through both ends: one polynomial along the straight way between them, with
    /// the slopes across it blended and a linear change of the second derivatives across it. What it
    /// gives for a rate differs from the other one by what the ends leave open.
    pub fn by_line(&self, compared: &Compared) -> Between {
        let [minimum, crossing] = &self.hessians;
        let (first, second) = (form(minimum, &self.way), form(crossing, &self.way));
        let [own, other] = [&first, &second].map(|pull| exact_dot_f64(pull, &self.way));
        let (energy, slope) = (self.energy, exact_dot_f64(&self.slope, &self.way));
        let coefficients = [
            0.0,
            0.0,
            0.5 * own,
            10.0 * energy - 4.0 * slope - 1.5 * own + 0.5 * other,
            -15.0 * energy + 7.0 * slope + 1.5 * own - other,
            6.0 * energy - 3.0 * slope - 0.5 * (own - other),
        ];
        let bends = |t: f64| along(&coefficients, t)[2];
        let least = 0.2 * own;
        let ends = [
            until(0.0, -STEP_OF_LINE, -FARTHEST[0], |t| {
                bends(t) > BEHIND * own
            }),
            until(1.0, STEP_OF_LINE, FARTHEST[1], |t| {
                bends(t) > BEYOND * other.max(least)
            }),
        ];
        let line = Piece {
            coefficients,
            ends,
            curvatures: [own, bends(ends[1]).max(least)],
        };
        let across = (first.iter().zip(&second).zip(&self.slope))
            .map(|((a, b), slope)| {
                [
                    0.0,
                    *a,
                    3.0 * slope - 2.0 * a - b,
                    -2.0 * slope + a + b,
                    0.0,
                    0.0,
                ]
            })
            .map(|coefficients| Piece {
                coefficients,
                ends,
                curvatures: [0.0; 2],
            })
            .collect();
        Between {
            way: self.way.clone(),
            normal: compared.normal.clone(),
            hessian: minimum.clone(),
            kind: Kind::Line {
                line,
                across,
                change: difference(crossing, minimum),
            },
        }
    }
}

/// A surface between the ends.
pub(super) struct Between {
    /// From the minimum to the crossing point.
    pub way: Vec<f64>,
    /// The part of the way that a displacement from the minimum has gone is its product with this.
    normal: Vec<f64>,
    /// Of the minimum, row-major.
    hessian: Vec<f64>,
    kind: Kind,
}

enum Kind {
    Directions {
        wells: Vec<Well>,
        rest: Rest,
    },
    Line {
        line: Piece,
        /// The slope across the line for each coordinate.
        across: Vec<Piece>,
        /// Second derivatives at the crossing point beyond those at the minimum.
        change: Vec<f64>,
    },
}

/// `3 t^2 - 2 t^3` between 0 and 1 with its derivatives, and a constant beside them.
fn blend(t: f64) -> [f64; 3] {
    match t {
        t if t <= 0.0 => [0.0; 3],
        t if t >= 1.0 => [1.0, 0.0, 0.0],
        t => [t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t), 6.0 - 12.0 * t],
    }
}

/// `t` between 0 and 1 with its derivatives. Behind each end a parabola goes on to a constant, so
/// that the slope has no step.
fn linear(t: f64) -> [f64; 3] {
    let behind = |far: f64| match far < FADES {
        true => [
            far - 0.5 * far * far / FADES,
            1.0 - far / FADES,
            -1.0 / FADES,
        ],
        false => [0.5 * FADES, 0.0, 0.0],
    };
    if t < 0.0 {
        let [value, slope, bend] = behind(-t);
        [-value, slope, -bend]
    } else if t > 1.0 {
        let [value, slope, bend] = behind(t - 1.0);
        [1.0 + value, slope, bend]
    } else {
        [t, 1.0, 0.0]
    }
}

impl Between {
    /// Energy, gradient and, if `second`, the row-major Hessian at a displacement from the minimum.
    pub fn at(&self, x: &[f64], second: bool) -> (f64, Vec<f64>, Vec<f64>) {
        let n = x.len();
        let part = exact_dot_f64(&self.normal, x);
        let beside: Vec<f64> = x.iter().zip(&self.way).map(|(x, d)| x - part * d).collect();
        // A slope for the displacement beside the way as one for the whole displacement.
        let without_way = |slope: &[f64]| -> Vec<f64> {
            let along = exact_dot_f64(slope, &self.way);
            let parts = slope.iter().zip(&self.normal);
            parts
                .map(|(slope, normal)| slope - along * normal)
                .collect()
        };
        let mut hessian = Vec::new();
        // The derivatives by the part of the way and by what is beside it, as those by `x`.
        let mut from_parts = |[by_part, twice]: [f64; 2],
                              slope: &[f64],
                              mixed: &[f64],
                              across: &dyn Fn(usize) -> f64|
         -> Vec<f64> {
            let slope = without_way(slope);
            if second {
                let rows: Vec<f64> = (0..n * n).map(across).collect();
                let half: Vec<f64> = rows.chunks_exact(n).flat_map(&without_way).collect();
                let columns = (0..n).map(|k| -> Vec<f64> {
                    let column: Vec<f64> = half.iter().skip(k).step_by(n).copied().collect();
                    without_way(&column)
                });
                hessian = columns.collect::<Vec<_>>().concat();
                let mixed = without_way(mixed);
                for (i, row) in hessian.chunks_exact_mut(n).enumerate() {
                    for (j, value) in row.iter_mut().enumerate() {
                        let [a, b] = [i, j].map(|k| self.normal[k]);
                        *value += twice * a * b + a * mixed[j] + mixed[i] * b;
                    }
                }
            }
            slope
                .iter()
                .zip(&self.normal)
                .map(|(slope, normal)| slope + by_part * normal)
                .collect()
        };
        match &self.kind {
            Kind::Directions { wells, rest } => {
                let [share, rate, bend] = blend(part);
                let pull = form(&self.hessian, x);
                let bends = form(&rest.hessian, &beside);
                let open: Vec<f64> = bends.iter().zip(&rest.slope).map(|(h, g)| h + g).collect();
                let value =
                    exact_dot_f64(&rest.slope, &beside) + 0.5 * exact_dot_f64(&bends, &beside);
                let slope = scaled(&open, share);
                let mixed = scaled(&open, rate);
                let mut gradient =
                    from_parts([rate * value, bend * value], &slope, &mixed, &|cell| {
                        share * rest.hessian[cell]
                    });
                let mut energies = vec![0.5 * exact_dot_f64(&pull, x), share * value];
                gradient.iter_mut().zip(&pull).for_each(|(g, h)| *g += h);
                hessian
                    .iter_mut()
                    .zip(&self.hessian)
                    .for_each(|(h, own)| *h += own);
                for well in wells {
                    let [energy, slope, bend] =
                        well.added.at(exact_dot_f64(&well.unit, x) / well.way);
                    let (slope, bend) = (slope / well.way, bend / (well.way * well.way));
                    energies.push(energy);
                    gradient
                        .iter_mut()
                        .zip(&well.unit)
                        .for_each(|(g, e)| *g += slope * e);
                    for (cell, value) in hessian.iter_mut().enumerate() {
                        *value += bend * well.unit[cell / n] * well.unit[cell % n];
                    }
                }
                (exact_sum_f64(&energies), gradient, hessian)
            }
            Kind::Line {
                line,
                across,
                change,
            } => {
                let [share, rate, bend] = linear(part);
                let [energy, along, twice] = line.at(part);
                let slopes: Vec<[f64; 3]> = across.iter().map(|own| own.at(part)).collect();
                let of_order = |k: usize| -> Vec<f64> { slopes.iter().map(|own| own[k]).collect() };
                let [value, first, turn] = [0, 1, 2].map(of_order);
                let (own, changed) = (form(&self.hessian, &beside), form(change, &beside));
                let bends: Vec<f64> = own
                    .iter()
                    .zip(&changed)
                    .map(|(a, b)| a + share * b)
                    .collect();
                let more = 0.5 * exact_dot_f64(&changed, &beside);
                let slope: Vec<f64> = value.iter().zip(&bends).map(|(g, h)| g + h).collect();
                let mixed: Vec<f64> = first
                    .iter()
                    .zip(&changed)
                    .map(|(g, h)| g + rate * h)
                    .collect();
                let by_part = along + exact_dot_f64(&first, &beside) + rate * more;
                let twice = twice + exact_dot_f64(&turn, &beside) + bend * more;
                let gradient = from_parts([by_part, twice], &slope, &mixed, &|cell| {
                    self.hessian[cell] + share * change[cell]
                });
                let energy = exact_sum_f64(&[
                    energy,
                    exact_dot_f64(&value, &beside),
                    0.5 * exact_dot_f64(&bends, &beside),
                ]);
                (energy, gradient, hessian)
            }
        }
    }
}

/// `ln` of the partition function of the vibrations with these squared frequencies, with its sign
/// changed and without `ln 2` for each.
fn free_energy(curvatures: &[f64], beta: f64) -> f64 {
    let parts = curvatures.iter().map(|curvature| {
        let half = 0.5 * beta * curvature.max(1e-12).sqrt();
        half + ln_certified(1.0 - exp_certified(-2.0 * half))
    });
    exact_sum_f64(&parts.collect::<Vec<_>>())
}

/// [`log_over_harmonic`] for levels that are close to each other: the classical integrals with the first
/// quantum term, which is the second derivative times `beta^2 / 24` in the exponent.
fn close_levels(
    energy: &dyn Fn(f64) -> f64,
    curvature: f64,
    beta: f64,
    far: f64,
    unit: f64,
) -> f64 {
    let step = 2.0 * far / (POINTS_OF_INTEGRAL - 1) as f64;
    let quantum = beta * beta / (24.0 * unit * unit);
    let sum = |of: &dyn Fn(f64) -> f64| {
        let parts = (0..POINTS_OF_INTEGRAL).map(|k| {
            let t = -far + k as f64 * step;
            let bend = (of(t + step) - 2.0 * of(t) + of(t - step)) / (step * step);
            exp_certified(-beta * of(t) - quantum * bend)
        });
        ln_certified(exact_sum_f64(&parts.collect::<Vec<_>>()))
    };
    sum(energy) - sum(&|t| 0.5 * curvature * t * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BETA: f64 = 1052.0;

    /// Two coupled vibrations with cubic and quartic terms.
    fn well(x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let (a, b) = (x[0], x[1]);
        let (k, l, c) = (2e-5, 9e-6, 3e-6);
        let (t, q, u) = (-1.5e-7, 2.5e-9, 8e-8);
        let energy = 0.5 * k * a * a
            + 0.5 * l * b * b
            + c * a * b
            + t * a.powi(3)
            + q * a.powi(4)
            + u * b.powi(3);
        let slope = vec![
            k * a + c * b + 3.0 * t * a * a + 4.0 * q * a.powi(3),
            l * b + c * a + 3.0 * u * b * b,
        ];
        let bends = vec![k + 6.0 * t * a + 12.0 * q * a * a, c, c, l + 6.0 * u * b];
        (energy, slope, bends)
    }

    fn ends(way: [f64; 2]) -> Ends {
        let (energy, slope, crossing) = well(&way);
        Ends {
            way: way.to_vec(),
            energy,
            slope,
            hessians: [well(&[0.0; 2]).2, crossing],
        }
    }

    fn surfaces(ends: &Ends) -> [Between; 2] {
        let compared = ends.compare(BETA).unwrap().unwrap();
        [ends.by_directions(&compared), ends.by_line(&compared)]
    }

    #[test]
    fn both_surfaces_go_through_both_ends() {
        // The last way is so short along one direction that this one has only a part of what it
        // misses there. The surface along the line has it in full.
        for (way, short) in [
            ([-40.0, 12.0], 0.0),
            ([35.0, 30.0], 0.0),
            ([-3.0, 45.0], 2e-2),
        ] {
            for (surface, off) in surfaces(&ends(way)).iter().zip([short, 0.0]) {
                for x in [[0.0; 2], way] {
                    let (energy, slope, bends) = surface.at(&x, true);
                    let known = well(&x);
                    let is_near = |a: f64, b: f64, rounding: f64| {
                        assert!((a - b).abs() < rounding + off * b.abs(), "{x:?}: {a} {b}");
                    };
                    is_near(energy, known.0, 1e-15);
                    for (a, b) in slope.iter().zip(&known.1) {
                        is_near(*a, *b, 1e-16);
                    }
                    for (a, b) in bends.iter().zip(&known.2) {
                        is_near(*a, *b, 1e-17);
                    }
                }
            }
        }
    }

    #[test]
    fn the_derivatives_are_those_of_the_energy() {
        // The second way is so short along one direction that this has only a part of a polynomial.
        for way in [[-40.0, 12.0], [-40.0, 0.4]] {
            for surface in surfaces(&ends(way)) {
                for part in [-0.7, 0.3, 0.8, 1.15, 1.6] {
                    let x = [part * way[0] + 3.0, part * way[1] - 2.0];
                    let (_, slope, bends) = surface.at(&x, true);
                    let step = 1e-3;
                    for i in 0..2 {
                        let side = |sign: f64| {
                            let mut x = x;
                            x[i] += sign * step;
                            surface.at(&x, false)
                        };
                        let [up, down] = [side(1.0), side(-1.0)];
                        let found = (up.0 - down.0) / (2.0 * step);
                        assert!((found - slope[i]).abs() < 1e-11, "{found} {}", slope[i]);
                        for j in 0..2 {
                            let found = (up.1[j] - down.1[j]) / (2.0 * step);
                            let own = bends[2 * i + j];
                            assert!((found - own).abs() < 1e-11, "{found} {own}");
                        }
                    }
                }
            }
        }
    }

    /// A way along the first coordinate only, and a second one that gets steeper on it. The ends
    /// do not say where, so the surfaces differ between them.
    #[test]
    fn the_surfaces_change_what_is_across_the_way_in_two_forms() {
        let (way, first, own, change) = (40.0, 2e-5, 9e-6, 6e-6);
        let ends = Ends {
            way: vec![way, 0.0],
            energy: 0.5 * first * way * way,
            slope: vec![first * way, 0.0],
            hessians: [
                vec![first, 0.0, 0.0, own],
                vec![first, 0.0, 0.0, own + change],
            ],
        };
        let known: [fn(f64) -> f64; 2] = [|t| t * t * (3.0 - 2.0 * t), |t| t];
        for (surface, share) in surfaces(&ends).iter().zip(known) {
            for t in [0.0, 0.2, 0.5, 0.9, 1.0] {
                let found = surface.at(&[t * way, 0.0], true).2[3];
                assert!(
                    (found - own - share(t) * change).abs() < 1e-15,
                    "{t}: {found}"
                );
            }
        }
    }

    /// The numbers are for one vibration across the way, by hand: `(ln(sinh b / sinh a))^2 / 4 h`.
    #[test]
    fn a_vibration_that_changes_on_the_way_pulls_on_it() {
        let (way, first) = (30.0_f64, 1e-5);
        let height = 0.5 * BETA * first * way * way;
        let error = |own: f64, crossing: f64| {
            let ends = Ends {
                way: vec![way, 0.0],
                energy: 0.5 * first * way * way,
                slope: vec![first * way, 0.0],
                hessians: [vec![first, 0.0, 0.0, own], vec![first, 0.0, 0.0, crossing]],
            };
            ends.compare(BETA).unwrap().unwrap().error(0.0)
        };
        for (own, crossing) in [(4e-6, 2.5e-5), (2.5e-5, 4e-6), (4e-6, 4e-6)] {
            let half = |curvature: f64| (0.5 * BETA * curvature.sqrt()).sinh().ln();
            let known = (half(crossing) - half(own)).powi(2) / (4.0 * height);
            let found = error(own, crossing);
            assert!(
                (found - known).abs() < 1e-9,
                "{own} {crossing}: {found} {known}"
            );
        }
    }

    #[test]
    fn a_linear_share_has_no_step() {
        for end in [-FADES, 0.0, 1.0, 1.0 + FADES] {
            let [low, high] = [-1e-9, 1e-9].map(|off| linear(end + off));
            assert!(
                (high[0] - low[0]).abs() < 1e-8 && (high[1] - low[1]).abs() < 1e-7,
                "{end}"
            );
        }
        for t in [-0.5, -0.03, 0.4, 1.06, 1.5] {
            let [low, high] = [-1e-5, 1e-5].map(|off| linear(t + off));
            let [_, slope, bend] = linear(t);
            for (k, known) in [slope, bend].into_iter().enumerate() {
                assert!(
                    ((high[k] - low[k]) / 2e-5 - known).abs() < 1e-6,
                    "{t} {known}"
                );
            }
        }
    }

    /// The change of the second derivatives is in a direction of its own, 37 degrees off the way.
    #[test]
    fn a_vanishing_change_along_the_way_turns_no_surface() {
        let normal = |size: f64| {
            let way = vec![40.0, 0.0];
            let first = [2e-5, 0.0, 0.0, 9e-6];
            // In units of k_B T along the way.
            let unit = 2.0 * size / (BETA * way[0] * way[0]);
            let change = [unit, 0.75 * unit, 0.75 * unit, 0.0];
            let crossing = first.iter().zip(change).map(|(a, b)| a + b).collect();
            let slope = form(&first, &way);
            let energy = 0.5 * exact_dot_f64(&slope, &way);
            let ends = Ends {
                way,
                energy,
                slope,
                hessians: [first.to_vec(), crossing],
            };
            ends.normal(BETA)
        };
        let turned = |size: f64| normal(size)[1] / normal(size)[0];
        let known = [
            (0.0, 0.0),
            (1e-9, 0.75e-7),
            (1e-3, 0.075),
            (0.02, 0.75),
            (1.0, 0.75),
        ];
        for (size, known) in known {
            let found = turned(size);
            assert!(
                (found - known).abs() < 1e-5 * known.max(1e-3),
                "{size}: {found} {known}"
            );
        }
        assert!((turned(0.009_999) - turned(0.010_001)).abs() < 1e-3);
    }

    #[test]
    fn a_harmonic_well_is_one_surface_at_both_ends() {
        let bends = vec![2e-5, 3e-6, 3e-6, 9e-6];
        let way = vec![-30.0, 20.0];
        let slope = form(&bends, &way);
        let ends = Ends {
            energy: 0.5 * exact_dot_f64(&slope, &way),
            slope,
            way,
            hessians: [bends.clone(), bends],
        };
        let compared = ends.compare(BETA).unwrap().unwrap();
        assert!(compared.are_one_surface() && !compared.is_too_soft());
        assert_eq!(compared.of_levels, 0.0);
        assert!(compared.error(0.0) < 1e-9);
    }

    /// Levels far apart, close to each other and too close for a grid. The values are from a
    /// script, which has levels on a grid down to 0.15 and the classical integral with its first
    /// quantum term below. Both agree to 1e-4 from 0.6 down.
    #[test]
    fn a_quartic_well_has_its_levels_at_every_distance() {
        for (apart, known) in [
            (3.0, -0.161),
            (1.0, -0.094_7),
            (0.4, -0.086_2),
            (0.03, -0.084_6),
        ] {
            let own = (apart / BETA).powi(2);
            let width = thermal_width(own, BETA).sqrt();
            for (share, known) in [(0.0, 0.0), (1.0, known)] {
                let energy =
                    |t: f64| 0.5 * own * t * t + share * own * t.powi(4) / (24.0 * width * width);
                let found = log_over_harmonic(&energy, own, BETA, width, 1.0).unwrap();
                assert!(
                    (found - known).abs() < 2e-4,
                    "{apart} {share}: {found} {known}"
                );
            }
        }
    }

    /// A quartic well has a mirror image, whose levels are those of the well.
    #[test]
    fn the_levels_of_a_quartic_well_are_those_of_its_mirror_image() {
        let (own, quartic, way) = (2e-5, 1.2e-8, 25.0_f64);
        let ends = Ends {
            way: vec![way],
            energy: 0.5 * own * way.powi(2) + quartic * way.powi(4),
            slope: vec![own * way + 4.0 * quartic * way.powi(3)],
            hessians: [vec![own], vec![own + 12.0 * quartic * way * way]],
        };
        let compared = ends.compare(BETA).unwrap().unwrap();
        assert!(!compared.are_one_surface() && !compared.is_too_soft() && !compared.is_softer());
        let [mirror, turned] = compared.wells[0].log_levels(BETA).unwrap();
        let energy = |x: f64| 0.5 * own * x * x + quartic * x.powi(4);
        let width = thermal_width(own, BETA).sqrt();
        let known = log_over_harmonic(&energy, own, BETA, width, 1.0).unwrap();
        assert!((mirror - known).abs() < 1e-3, "{mirror} {known}");
        // The first order of the quartic term is three times the squared width to the second power.
        let first = -3.0 * BETA * quartic * width.powi(4);
        assert!(known < 0.0 && known > first, "{known} {first}");
        assert!(turned > mirror && turned.abs() < mirror.abs());
    }

    #[test]
    fn a_well_that_gets_much_softer_has_no_surface() {
        let of = |quartic: f64| {
            let (own, way) = (2e-5, 25.0_f64);
            let ends = Ends {
                way: vec![way],
                energy: 0.5 * own * way.powi(2) + quartic * way.powi(4),
                slope: vec![own * way + 4.0 * quartic * way.powi(3)],
                hessians: [vec![own], vec![own + 12.0 * quartic * way * way]],
            };
            ends.compare(BETA).unwrap().unwrap()
        };
        let [little, much] = [-1e-10, -1.5e-9].map(of);
        assert!(little.is_softer() && !little.is_too_soft() && !little.are_one_surface());
        assert!(much.is_softer() && much.is_too_soft());
    }
}
