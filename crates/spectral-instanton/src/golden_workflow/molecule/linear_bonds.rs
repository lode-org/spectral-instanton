//! Rate of a linear molecule of three atoms from files on surfaces in its bonds and its angle.
//!
//! The quadratic surface of a linear crossing point makes the bends too stiff where a bond is
//! stretched, see [`Molecule::has_stiff_bends`]. The same files fix a better reactant. Every Morse
//! bond with the slope and the force constant of the crossing point differs only in its steepness
//! `a`, and the minimum says which one it is, because the slope is zero there:
//! ```text
//! V(y) = A (exp(-a y) - 1) + B (exp(-2 a y) - 1),   A = -(K + 2 a g) / a^2,   B = (K + a g) / (2 a^2),
//! ```
//! with `y` from the crossing point and a parabola for `a = 0`. The force constant of the bend
//! changes as an exponential from its value at the minimum to that at the crossing point. The
//! product has one file and is quadratic in the bonds and the angle.
//!
//! What no file says is a part of the error, from the same rate on changed surfaces: how the bonds
//! and the bend of the product change, the fourth order of the bend, the steepness of a bond that
//! hardly moves, and that a bond is not exactly a Morse bond.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use super::straight_levels::on_axis;
use super::*;
use crate::workflow::EngineEval;

/// Largest steepness of a bond in the literature, per angstrom.
const STEEPEST: f64 = 3.0;
/// Lowest and highest fourth order of a bend in the literature: `c` in `k w^2 (1 + c w^2) / 2`.
const FOURTH_ORDERS: [f64; 2] = [-1.0 / 12.0, 16.0 / 12.0];
/// Doubt about a steepness, per bohr, that is too small to change a rate.
const KNOWN_STEEPNESS: f64 = 0.02;
/// Shortest way of a bond, in bohr, with a second form that the files fix.
const WAY_OF_A_BOND: f64 = 1e-4;
/// Largest steepness of the search and its step, per bohr.
const SEARCHED: f64 = 6.0;
const SEARCH_STEP: f64 = 0.005;
/// Steepness below which a bond is a polynomial of third order, per bohr.
const FLAT: f64 = 1e-4;
/// Points of both surfaces after which the search for a path ends.
const MOST_POINTS: usize = 20_000;

/// The rate of a linear molecule from files on Morse bonds and an angle.
#[derive(Clone, Debug, Serialize)]
pub struct LinearBondsRecord {
    /// Steepness of both bonds of the reactant, from the first to the third atom of the line.
    pub steepness_per_angstrom: [f64; 2],
    /// Parts of `ln_rate_error` for what the files leave open. The first one is for the bonds and
    /// the bend of the product. `None` where the row has no error, and where a changed surface has no
    /// rate.
    pub ln_change_by_product: Option<f64>,
    pub ln_change_by_fourth_order: Option<f64>,
    pub ln_change_by_steepness: Option<f64>,
    pub ln_change_by_form: Option<f64>,
}

impl LinearBondsRecord {
    fn open(&self) -> Option<f64> {
        let parts = [
            self.ln_change_by_product,
            self.ln_change_by_fourth_order,
            self.ln_change_by_steepness,
            self.ln_change_by_form,
        ];
        parts.into_iter().sum()
    }
}

/// A bond with a slope and a force constant at the crossing point, where its energy is zero.
#[derive(Clone, Copy, Debug)]
struct Morse {
    slope: f64,
    constant: f64,
    steepness: f64,
}

impl Morse {
    /// Energy, slope and curvature at the distance `y` from the crossing point.
    fn at(&self, y: f64) -> [f64; 3] {
        let Self {
            slope: g,
            constant: k,
            steepness: a,
        } = *self;
        if a.abs() < FLAT {
            let third = -a * (3.0 * k + 2.0 * a * g);
            return [
                y * (g + y * (0.5 * k + y * third / 6.0)),
                g + y * (k + 0.5 * y * third),
                k + third * y,
            ];
        }
        let [first, second] = [-(k + 2.0 * a * g) / (a * a), (k + a * g) / (2.0 * a * a)];
        let change = (-a * y).exp_m1();
        let decay = change + 1.0;
        [
            first * change + second * change * (change + 2.0),
            -a * decay * (first + 2.0 * second * decay),
            a * a * decay * (first + 4.0 * second * decay),
        ]
    }
}

/// The root of `of` that is nearest to zero, within [`SEARCHED`].
fn nearest_root(of: impl Fn(f64) -> f64) -> Option<f64> {
    let middle = of(0.0);
    if middle == 0.0 {
        return Some(0.0);
    }
    let mut before = [(0.0, middle); 2];
    for step in 1..=(SEARCHED / SEARCH_STEP).round() as usize {
        let far = step as f64 * SEARCH_STEP;
        let mut found: Option<f64> = None;
        for (last, side) in before.iter_mut().zip([1.0, -1.0]) {
            let here = (side * far, of(side * far));
            if last.1 * here.1 <= 0.0 {
                let (mut near, mut end) = (*last, here.0);
                for _ in 0..60 {
                    let half = 0.5 * (near.0 + end);
                    let value = of(half);
                    if near.1 * value <= 0.0 {
                        end = half;
                    } else {
                        near = (half, value);
                    }
                }
                let root = 0.5 * (near.0 + end);
                found = Some(found.map_or(root, |other| match root.abs() < other.abs() {
                    true => root,
                    false => other,
                }));
            }
            *last = here;
        }
        if found.is_some() {
            return found;
        }
    }
    None
}

/// What a file says along the line of its molecule and across it.
#[derive(Clone, Copy, Debug)]
struct OnLine {
    lengths: [f64; 2],
    energy: f64,
    slopes: [f64; 2],
    constants: [f64; 2],
    /// Force constant between the two bonds.
    between: f64,
    /// Force constant of the angle.
    bend: f64,
}

impl OnLine {
    fn of(state: &State, axis: [f64; 3], order: [usize; 3], lengths: [f64; 2]) -> Self {
        let [first, _, last] = order;
        let slope = |atom: usize| exact_dot_f64(&state.gradient[3 * atom..3 * atom + 3], &axis);
        let block = |i: usize, j: usize| {
            [0, 1, 2].map(|k| [0, 1, 2].map(|l| state.hessian[9 * (3 * i + k) + 3 * j + l]))
        };
        let along = |block: &[[f64; 3]; 3]| {
            let rows = block.map(|row| exact_dot_f64(&row, &axis));
            exact_dot_f64(&rows, &axis)
        };
        let ends = block(first, last);
        let across = 0.5 * (ends[0][0] + ends[1][1] + ends[2][2] - along(&ends));
        Self {
            lengths,
            energy: state.energy,
            slopes: [-slope(first), slope(last)],
            constants: [first, last].map(|atom| along(&block(atom, atom))),
            between: -along(&ends),
            bend: lengths[0] * lengths[1] * across,
        }
    }
}

/// A state of three atoms in its two bonds and the angle from the straight line.
#[derive(Clone, Copy, Debug)]
struct InBonds {
    order: [usize; 3],
    lengths: [f64; 2],
    energy: f64,
    bonds: [Morse; 2],
    between: f64,
    /// The force constant of the bend is `bend exp(-c_1 y_1 - c_2 y_2)`.
    bend: f64,
    along_bonds: [f64; 2],
    /// `k_4` in `(k + k_4 w^2) w^2 / 2` for the angle `w`.
    fourth: f64,
}

/// Energy with its derivatives by both lengths and the cosine of the angle at the middle atom.
struct ByLengths {
    energy: f64,
    first: [f64; 3],
    second: [[f64; 3]; 3],
}

impl InBonds {
    /// A state as its file has it, with the parabolas of its bonds.
    fn of_file(file: &OnLine, order: [usize; 3]) -> Self {
        let bond = |which: usize| Morse {
            slope: file.slopes[which],
            constant: file.constants[which],
            steepness: 0.0,
        };
        Self {
            order,
            lengths: file.lengths,
            energy: file.energy,
            bonds: [bond(0), bond(1)],
            between: file.between,
            bend: file.bend,
            along_bonds: [0.0; 2],
            fourth: 0.0,
        }
    }

    fn steep(mut self, steepness: [f64; 2]) -> Self {
        for (bond, steepness) in self.bonds.iter_mut().zip(steepness) {
            bond.steepness = steepness;
        }
        self
    }

    /// `cosine` is -1 on the line, and `sine` belongs to the same angle.
    fn by_lengths(&self, lengths: [f64; 2], cosine: f64, sine: f64) -> ByLengths {
        let y = [0, 1].map(|i| lengths[i] - self.lengths[i]);
        let bonds = [0, 1].map(|i| self.bonds[i].at(y[i]));
        let angle = sine.atan2(-cosine);
        let square = angle * angle;
        // The derivatives of the square of the angle by the cosine, which the line has too.
        let [slope, bend] = match angle < 0.01 {
            true => [2.0 * (1.0 + square / 6.0), 2.0 / 3.0 * (1.0 + 0.4 * square)],
            false => [
                2.0 * angle / sine,
                2.0 * (sine + angle * cosine) / sine.powi(3),
            ],
        };
        let [c, d] = self.along_bonds;
        let constant = self.bend * (-c * y[0] - d * y[1]).exp();
        let half = 0.5 * constant * square;
        let by_square = 0.5 * constant + self.fourth * square;
        let mixed = |rate: f64| -0.5 * rate * constant * slope;
        let between = self.between + c * d * half;
        ByLengths {
            energy: self.energy
                + bonds[0][0]
                + bonds[1][0]
                + self.between * y[0] * y[1]
                + half
                + 0.5 * self.fourth * square * square,
            first: [
                bonds[0][1] + self.between * y[1] - c * half,
                bonds[1][1] + self.between * y[0] - d * half,
                by_square * slope,
            ],
            second: [
                [bonds[0][2] + c * c * half, between, mixed(c)],
                [between, bonds[1][2] + d * d * half, mixed(d)],
                [
                    mixed(c),
                    mixed(d),
                    by_square * bend + self.fourth * slope * slope,
                ],
            ],
        }
    }

    /// Energy, gradient and, where it is asked for, the Hessian.
    fn at(&self, x: &[f64], with_hessian: bool) -> (f64, Vec<f64>, Vec<f64>) {
        let atom = |i: usize| [0, 1, 2].map(|k| x[3 * self.order[i] + k]);
        let [first, middle, last] = [atom(0), atom(1), atom(2)];
        let ways = [first, last].map(|end| [0, 1, 2].map(|k| end[k] - middle[k]));
        let lengths = ways.map(|way| blue_norm2(&way));
        let [u, v] = [0, 1].map(|i| ways[i].map(|part| part / lengths[i]));
        let cosine = exact_dot_f64(&u, &v);
        let normal = [0, 1, 2].map(|k| {
            let [l, m] = [(k + 1) % 3, (k + 2) % 3];
            u[l] * v[m] - u[m] * v[l]
        });
        let found = self.by_lengths(lengths, cosine, blue_norm2(&normal));
        // By the two ways from the middle atom: the lengths and the cosine.
        let turned = [
            [0, 1, 2].map(|k| (v[k] - cosine * u[k]) / lengths[0]),
            [0, 1, 2].map(|k| (u[k] - cosine * v[k]) / lengths[1]),
        ];
        let by = |which: usize, k: usize| -> [f64; 3] {
            match which {
                0 => [u[k], 0.0, turned[0][k]],
                _ => [0.0, v[k], turned[1][k]],
            }
        };
        let share = |which: usize, k: usize| exact_dot_f64(&by(which, k), &found.first);
        let mut gradient = vec![0.0; 9];
        let [i, j, l] = self.order;
        for k in 0..3 {
            let [a, b] = [share(0, k), share(1, k)];
            gradient[3 * i + k] = a;
            gradient[3 * l + k] = b;
            gradient[3 * j + k] = -a - b;
        }
        if !with_hessian {
            return (found.energy, gradient, Vec::new());
        }
        let same = |k: usize, m: usize| f64::from(u8::from(k == m));
        let units = [u, v];
        let second = |p: usize, k: usize, q: usize, m: usize| {
            let [a, b] = [by(p, k), by(q, m)];
            let rows = found.second.map(|row| exact_dot_f64(&row, &b));
            let of_slopes = exact_dot_f64(&a, &rows);
            let [own, other] = [units[p], units[1 - p]];
            if p == q {
                let of_length = (same(k, m) - own[k] * own[m]) / lengths[p];
                let of_cosine = (3.0 * cosine * own[k] * own[m]
                    - own[k] * other[m]
                    - other[k] * own[m]
                    - cosine * same(k, m))
                    / (lengths[p] * lengths[p]);
                of_slopes + found.first[p] * of_length + found.first[2] * of_cosine
            } else {
                let of_cosine = (same(k, m) - own[k] * own[m] - other[k] * other[m]
                    + cosine * own[k] * other[m])
                    / (lengths[0] * lengths[1]);
                of_slopes + found.first[2] * of_cosine
            }
        };
        let mut hessian = vec![0.0; 81];
        // Each way is the place of an end less that of the middle atom.
        let places = [[(i, 1.0), (j, -1.0)], [(l, 1.0), (j, -1.0)]];
        for (p, q) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            for k in 0..3 {
                for m in 0..3 {
                    let value = second(p, k, q, m);
                    for (row, sign) in places[p] {
                        for (column, other) in places[q] {
                            hessian[9 * (3 * row + k) + 3 * column + m] += sign * other * value;
                        }
                    }
                }
            }
        }
        (found.energy, gradient, hessian)
    }

    /// The change of both lengths from the crossing point to the minimum next to `near`.
    fn minimum(&self, near: [f64; 2]) -> Result<[f64; 2], SiError> {
        let mut y = near;
        for _ in 0..50 {
            let found = [0, 1].map(|i| self.bonds[i].at(y[i]));
            let slopes = [
                found[0][1] + self.between * y[1],
                found[1][1] + self.between * y[0],
            ];
            let [a, b, c] = [found[0][2], self.between, found[1][2]];
            let whole = a * c - b * b;
            if !(a > 0.0 && whole > 0.0) {
                break;
            }
            let step = [
                (b * slopes[1] - c * slopes[0]) / whole,
                (b * slopes[0] - a * slopes[1]) / whole,
            ];
            y = [y[0] + step[0], y[1] + step[1]];
            if step.iter().all(|step| step.abs() < 1e-12) {
                return Ok(y);
            }
        }
        Err(SiError::value(
            "the bonds through both files have no minimum next to that of the reactant",
        ))
    }
}

/// How a surface differs from the one that has the rate.
#[derive(Clone, Copy, Default)]
struct Changed {
    /// Steepness of the bonds of the reactant.
    steepness: Option<[f64; 2]>,
    /// That of the product, whose file has none.
    of_product: [f64; 2],
    /// Whether the bend of the product changes along the bonds as that of the reactant.
    bend_of_product: bool,
    fourth_orders: [f64; 2],
}

/// The two files of the reactant and that of the product along one line.
struct Files {
    order: [usize; 3],
    minimum: OnLine,
    crossing: OnLine,
    product: OnLine,
    /// From the minimum to the crossing point.
    way: [f64; 2],
}

impl Files {
    fn steepness(&self) -> [f64; 2] {
        [0, 1].map(|i| {
            let bond = |steepness: f64| Morse {
                slope: self.crossing.slopes[i],
                constant: self.crossing.constants[i],
                steepness,
            };
            let pull = self.crossing.between * self.way[1 - i];
            match self.doubt(i) > STEEPEST * BOHR_TO_ANGSTROM {
                true => 0.0,
                false => nearest_root(|a| bond(a).at(-self.way[i])[1] - pull).unwrap_or(0.0),
            }
        })
    }

    /// What an error of the slope at the crossing point makes of the steepness of a bond.
    fn doubt(&self, bond: usize) -> f64 {
        let way = self.way[bond];
        GRADIENT_ERROR / (1.5 * self.crossing.constants[bond] * way * way)
    }

    fn states(&self, steepness: [f64; 2], changed: Changed) -> [InBonds; 2] {
        let [first, second] = self.way;
        let whole = first * first + second * second;
        let rate = match whole > 0.0 {
            true => ln_certified(self.minimum.bend / self.crossing.bend) / whole,
            false => 0.0,
        };
        let along_bonds = self.way.map(|way| rate * way);
        let [of_reactant, of_product] = changed.fourth_orders;
        let reactant = InBonds {
            along_bonds,
            fourth: of_reactant * self.crossing.bend,
            ..InBonds::of_file(&self.crossing, self.order)
        };
        let product = InBonds {
            along_bonds: if changed.bend_of_product {
                along_bonds
            } else {
                [0.0; 2]
            },
            fourth: of_product * self.product.bend.abs(),
            ..InBonds::of_file(&self.product, self.order)
        };
        [
            reactant.steep(changed.steepness.unwrap_or(steepness)),
            product.steep(changed.of_product),
        ]
    }

    /// The reactant with the force constants of the minimum, whose steepness comes from the slope at
    /// the crossing point.
    fn of_the_minimum(&self, steepness: [f64; 2]) -> [InBonds; 2] {
        let [mut reactant, product] = self.states(steepness, Changed::default());
        reactant.between = self.minimum.between;
        for (i, bond) in reactant.bonds.iter_mut().enumerate() {
            let way = self.way[i];
            if way.abs() <= WAY_OF_A_BOND {
                continue;
            }
            let constant = self.minimum.constants[i];
            let slope = self.crossing.slopes[i] - self.minimum.between * self.way[1 - i];
            let found = nearest_root(|a| {
                let decay = (-a * way).exp();
                let stretched = match a == 0.0 {
                    true => way,
                    false => -(-a * way).exp_m1() / a,
                };
                constant * decay * stretched - slope
            });
            bond.steepness = found.unwrap_or(0.0);
            let decay = (-bond.steepness * way).exp();
            bond.constant = constant * decay * (2.0 * decay - 1.0);
        }
        [reactant, product]
    }
}

/// The molecule on two such surfaces.
struct OnSurfaces {
    molecule: Molecule,
    /// Energy of the crossing point above the minimum of these surfaces, less that in the files.
    raised: f64,
    points: Arc<AtomicUsize>,
}

impl OnSurfaces {
    fn row(&self, temperature: f64, coupling: f64) -> Result<(GoldenRecord, f64), Refusal> {
        self.points.store(0, Ordering::Relaxed);
        // The line for engines would need far more points, so the check is that of files.
        let (row, _) = self.molecule.row_of_paths(temperature, coupling, false);
        if self.points.load(Ordering::Relaxed) > MOST_POINTS {
            return Err(Refusal {
                kind: "numerical-refusal".to_string(),
                reason: format!(
                    "the search for the path is not over at its limit of {MOST_POINTS} points"
                ),
            });
        }
        match row.ln_rate {
            Some(log) => {
                let moved = self.raised / (KB_HARTREE * temperature);
                Ok((row, log + moved))
            }
            None => Err(row.refusal.unwrap_or_else(|| Refusal {
                kind: "no-rate".to_string(),
                reason: "there is no rate".to_string(),
            })),
        }
    }
}

/// A linear molecule from files with the surfaces through them, or why it has none.
pub(super) struct LinearBonds {
    steepness: [f64; 2],
    own: OnSurfaces,
    /// The bend of the product changes as that of the reactant.
    bend_of_product: Option<OnSurfaces>,
    bonds_of_product: [Option<OnSurfaces>; 3],
    fourth_orders: [Option<OnSurfaces>; 4],
    /// For the bonds whose steepness is in doubt.
    steeper: Vec<Option<OnSurfaces>>,
    of_the_minimum: Option<OnSurfaces>,
}

impl LinearBonds {
    fn new(molecule: &Molecule) -> Result<Self, SiError> {
        let files = molecule.files_on_a_line()?;
        for (name, bend) in [
            ("minimum", files.minimum.bend),
            ("crossing point", files.crossing.bend),
        ] {
            if bend.is_nan() || bend <= 0.0 {
                return Err(SiError::value(format!(
                    "the reactant has no force against its bend at the {name}"
                )));
            }
        }
        let largest = STEEPEST * BOHR_TO_ANGSTROM;
        let steepness = files.steepness();
        let doubts = [0, 1].map(|i| files.doubt(i));
        for i in 0..2 {
            let [low, high] = [steepness[i] - doubts[i], steepness[i] + doubts[i]];
            // Written so that a number that is none does not pass.
            if !(high >= 0.0 && low <= largest) {
                return Err(SiError::value(format!(
                    "the bond {} would need the steepness {:.2} per angstrom, and bonds have 0 to \
                     {STEEPEST}",
                    files.name_of(i, &molecule.elements),
                    steepness[i] / BOHR_TO_ANGSTROM
                )));
            }
        }
        let on = |states: [InBonds; 2]| OnSurfaces::new(molecule, &files, states);
        let changed = |changed: Changed| on(files.states(steepness, changed)).ok();
        let steeper = (0..2).filter(|i| doubts[*i] > KNOWN_STEEPNESS).map(|i| {
            let mut own = steepness;
            own[i] = (own[i] + doubts[i]).min(largest);
            changed(Changed {
                steepness: Some(own),
                ..Changed::default()
            })
        });
        let [low, high] = FOURTH_ORDERS;
        Ok(Self {
            own: on(files.states(steepness, Changed::default()))?,
            bend_of_product: changed(Changed {
                bend_of_product: true,
                ..Changed::default()
            }),
            bonds_of_product: [[largest, 0.0], [0.0, largest], [largest; 2]].map(|of_product| {
                changed(Changed {
                    of_product,
                    ..Changed::default()
                })
            }),
            fourth_orders: [[low, low], [low, high], [high, low], [high, high]].map(
                |fourth_orders| {
                    changed(Changed {
                        fourth_orders,
                        ..Changed::default()
                    })
                },
            ),
            steeper: steeper.collect(),
            of_the_minimum: on(files.of_the_minimum(steepness)).ok(),
            steepness,
        })
    }

    /// What the files leave open in a rate with the logarithm `log`.
    fn left_open(&self, log: f64, temperature: f64, coupling: f64) -> LinearBondsRecord {
        let change = |on: &Option<OnSurfaces>| {
            let (_, other) = on.as_ref()?.row(temperature, coupling).ok()?;
            Some((other - log).abs())
        };
        let largest = |all: &[Option<OnSurfaces>]| {
            (all.iter().map(change)).try_fold(0.0, |most: f64, one| Some(most.max(one?)))
        };
        LinearBondsRecord {
            ln_change_by_product: change(&self.bend_of_product)
                .zip(largest(&self.bonds_of_product))
                .map(|(bend, bonds)| bend + bonds),
            ln_change_by_fourth_order: largest(&self.fourth_orders),
            ln_change_by_steepness: (self.steeper.iter().map(change))
                .try_fold(0.0, |sum, one| Some(sum + one?)),
            ln_change_by_form: change(&self.of_the_minimum),
            ..self.only_steepness()
        }
    }

    fn only_steepness(&self) -> LinearBondsRecord {
        LinearBondsRecord {
            steepness_per_angstrom: self.steepness.map(|a| a / BOHR_TO_ANGSTROM),
            ln_change_by_product: None,
            ln_change_by_fourth_order: None,
            ln_change_by_steepness: None,
            ln_change_by_form: None,
        }
    }
}

impl Files {
    fn name_of(&self, bond: usize, elements: &[String]) -> String {
        let ends = [self.order[bond], self.order[bond + 1]];
        ends.map(|atom| elements[atom].as_str()).join("-")
    }
}

impl OnSurfaces {
    fn new(of_files: &Molecule, files: &Files, states: [InBonds; 2]) -> Result<Self, SiError> {
        let points = Arc::new(AtomicUsize::new(0));
        let bottom = states[0].minimum(files.way.map(|way| -way))?;
        let (axis, order, lengths) = on_axis(&of_files.minimum, None).ok_or_else(not_on_a_line)?;
        let mut minimum = of_files.minimum.clone();
        for (which, end) in [(0, order[0]), (1, order[2])] {
            let longer = files.crossing.lengths[which] + bottom[which] - lengths[which];
            let side = if which == 0 { -1.0 } else { 1.0 };
            for k in 0..3 {
                minimum[3 * end + k] += side * longer * axis[k];
            }
        }
        let engines = states.map(|state| {
            let (asked, looked) = (Arc::clone(&points), Arc::clone(&points));
            let value: EngineEval = Box::new(move |x: &[f64]| {
                count(&asked)?;
                let (energy, gradient, _) = state.at(x, false);
                Ok((energy, gradient))
            });
            let mut gate = RgpotGate::new(value);
            gate.set_hessian(move |x| {
                count(&looked)?;
                Ok(state.at(x, true).2)
            });
            RefCell::new(gate)
        });
        let well = State::of_engine(&engines[0], &minimum)?;
        let crossed = [
            State::of_engine(&engines[0], &of_files.crossing)?,
            State::of_engine(&engines[1], &of_files.crossing)?,
        ];
        let zero = well.energy;
        let elements = &of_files.elements;
        let molecule = Molecule::new(
            &of_files.masses_amu,
            (elements.clone(), minimum, well),
            (elements.clone(), of_files.crossing.clone(), crossed),
            Some(Engines::new(engines, zero, 0)),
        )?;
        // The two bonds of these surfaces differ also where equal atoms make them the same, and
        // the files know that.
        Ok(Self {
            molecule: Molecule {
                crossings: of_files.crossings.clone(),
                images: of_files.images.clone(),
                ..molecule
            },
            raised: -zero,
            points,
        })
    }
}

fn count(points: &AtomicUsize) -> Result<(), SiError> {
    match points.fetch_add(1, Ordering::Relaxed) < MOST_POINTS {
        true => Ok(()),
        false => Err(SiError::runtime("the search has no points left")),
    }
}

fn not_on_a_line() -> SiError {
    SiError::value("the three atoms are not on one line in the same order in both structures")
}

impl Molecule {
    fn files_on_a_line(&self) -> Result<Files, SiError> {
        let (axis, order, lengths) = on_axis(&self.minimum, None).ok_or_else(not_on_a_line)?;
        let minimum = OnLine::of(&self.reactant, axis, order, lengths);
        let (axis, _, lengths) = on_axis(&self.crossing, Some(order)).ok_or_else(not_on_a_line)?;
        let [crossing, product] =
            (self.crossed.each_ref()).map(|state| OnLine::of(state, axis, order, lengths));
        Ok(Files {
            order,
            way: [0, 1].map(|i| crossing.lengths[i] - minimum.lengths[i]),
            minimum,
            crossing,
            product,
        })
    }

    /// Whether both states rise in the same direction at the crossing point of the files.
    fn is_inverted_at_the_crossing(&self) -> bool {
        let channels = self.channels(Rotation::Without);
        let inverted = |channel: &Channel<'_>| !is_normal(start_share(channel.normal().1));
        channels.is_ok_and(|channels| channels.iter().any(inverted))
    }

    /// The row of a temperature on [`LinearBonds`], for a molecule whose quadratic surface has stiff
    /// bends. An error is the reason why it keeps the quadratic surface. `None` for all others.
    pub(super) fn row_on_bonds(
        &self,
        temperature: f64,
        coupling: f64,
    ) -> Option<Result<GoldenRecord, String>> {
        if !self.has_stiff_bends() || self.elements.len() != 3 || self.has_bridge {
            return None;
        }
        let started = Instant::now();
        if self.crossings.wells != 1 {
            return Some(Err("several wells share the crossing point".to_string()));
        }
        if self.is_inverted_at_the_crossing() {
            // It is an integral over real time there, which takes minutes with all parts of its
            // error.
            return Some(Err(
                "the crossing is inverted, and there such rates are not checked".to_string(),
            ));
        }
        let beta = 1.0 / (KB_HARTREE * temperature);
        let found = || -> Result<GoldenRecord, String> {
            let of_files = (self.minimum_error(beta)).map_err(|error| error.to_string())?;
            let bonds = self.bonds.get_or_init(|| {
                let bonds = LinearBonds::new(self).map(Box::new);
                bonds.map_err(|error| error.to_string())
            });
            let bonds = bonds.as_ref().map_err(String::clone)?;
            let (row, log) =
                (bonds.own.row(temperature, coupling)).map_err(|refusal| refusal.reason)?;
            let open = match row.ln_rate_error {
                Some(_) => bonds.left_open(log, temperature, coupling),
                None => bonds.only_steepness(),
            };
            let warnings = [
                self.found[0].warning("the reactant", "its minimum", beta),
                self.found[1].warning("the crossing point", "the lowest crossing", beta),
            ];
            let mut found = self.found.iter();
            let hidden = found.any(|found| matches!(found, Found::Hidden(_)));
            let unequal = fourth_order::is_doubtful(&self.fourth_orders, beta);
            let noise = unequal
                .then(|| fourth_order::warning(&self.fourth_orders, None, beta, true))
                .flatten();
            Ok(GoldenRecord {
                wall_seconds: started.elapsed().as_secs_f64(),
                ..row.on_bonds(
                    log,
                    (open, of_files, hidden || unequal),
                    warnings.into_iter().flatten().chain(noise),
                    OntoLine::at(&self.moved, beta),
                )
            })
        };
        Some(found())
    }
}

impl GoldenRecord {
    /// This row of the surfaces in the bonds with the rate `log`, which counts from the energy of
    /// the files, and with all parts of its error.
    fn on_bonds(
        self,
        log: f64,
        (open, of_files, doubtful): (LinearBondsRecord, f64, bool),
        warnings: impl Iterator<Item = String>,
        moved: Option<OntoLine>,
    ) -> Self {
        let more = open.open().map(|open| open + of_files);
        let error = self.ln_rate_error.zip(more).map(|(own, more)| own + more);
        let error = error.filter(|error| error.is_finite());
        let too_wide = error.is_none_or(|error| error > valence::LARGEST_ERROR);
        let left_open = (self.ln_rate_error.is_some() && too_wide).then(|| {
            let what =
                "the files of a linear molecule do not say how the bonds and the bend change \
                        in the product, nor the fourth order of the bend";
            match more {
                Some(more) => format!("{what}. That counts {more:.2} in the error"),
                None => format!(
                    "{what}. A rate with one of these changes is missing, so no error can be given"
                ),
            }
        });
        let factor = self.ln_rate.map_or(1.0, |own| exp_certified(log - own));
        let channels = self.channels.map(|channels| {
            let channel = |own: ChannelRecord| ChannelRecord {
                rate_per_s: own.rate_per_s.map(|rate| rate * factor),
                ln_error: own.ln_error.zip(more).map(|(own, more)| own + more),
                moved_onto_line: moved,
                ..own
            };
            channels.into_iter().map(channel).collect()
        });
        Self {
            status: match self.status {
                "ok" if too_wide || doubtful => "approximate",
                status => status,
            },
            rate_per_s: self.rate_per_s.map(|rate| rate * factor),
            classical_rate_per_s: self.classical_rate_per_s.map(|rate| rate * factor),
            ln_rate: Some(log),
            ln_rate_error: error,
            ln_rate_range: None,
            noise_bar: None,
            engine_calls: None,
            warning: joined(self.warning.into_iter().chain(left_open).chain(warnings)),
            channels,
            linear_bonds: Some(open),
            ..self
        }
        .with_a_number()
    }

    /// The row of the quadratic surfaces with the reason why it is not one of [`LinearBonds`].
    pub(super) fn without_bonds(self, reason: &str) -> Self {
        if self.refusal.is_some() {
            return self;
        }
        let reason = format!("there is no rate in bonds and angles in its place: {reason}");
        Self {
            warning: joined(self.warning.into_iter().chain([reason])),
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASSES: [f64; 3] = [15.9949, 12.0, 31.97207];
    const O_C_S: [(&str, f64); 3] = [("O", MASSES[0]), ("C", MASSES[1]), ("S", MASSES[2])];
    const COUPLING: f64 = 50.0 * INVERSE_CM;
    /// From the crossing point to the minimum.
    const WAY: [f64; 2] = [-0.02, -0.25];

    /// Both states at the crossing point. The minimum of the reactant is at [`WAY`] for the
    /// steepness that it is asked for.
    fn states(steepness: [f64; 2]) -> [InBonds; 2] {
        let mut reactant = InBonds {
            order: [0, 1, 2],
            lengths: [2.21, 3.2],
            energy: 0.03,
            bonds: [1.0, 0.25].map(|constant| Morse {
                slope: 0.0,
                constant,
                steepness: 0.0,
            }),
            between: 0.03,
            bend: 0.08,
            along_bonds: [0.1, 1.2],
            fourth: 0.0,
        }
        .steep(steepness);
        for i in 0..2 {
            let pull = reactant.between * WAY[1 - i];
            let bond = reactant.bonds[i];
            // The slope at the minimum is linear in the slope at the crossing point.
            let [none, one] = [0.0, 1.0].map(|slope| Morse { slope, ..bond }.at(WAY[i])[1]);
            reactant.bonds[i].slope = -(none + pull) / (one - none);
        }
        let product = InBonds {
            bonds: [0.0, -0.1].map(|slope| Morse {
                slope,
                constant: 0.6 + 5.0 * slope,
                steepness: 0.0,
            }),
            between: 0.0,
            along_bonds: [0.0; 2],
            ..reactant
        };
        [reactant, product]
    }

    /// Places of the atoms in the order of the molecule, on a line that is along no axis.
    fn places(state: &InBonds, way: [f64; 2], axis: [f64; 3]) -> Vec<f64> {
        let lengths = [0, 1].map(|i| state.lengths[i] + way[i]);
        let mut x = vec![0.0; 9];
        for (atom, at) in state
            .order
            .into_iter()
            .zip([0.0, lengths[0], lengths[0] + lengths[1]])
        {
            for k in 0..3 {
                x[3 * atom + k] = at * axis[k] + 0.3;
            }
        }
        x
    }

    const AXIS: [f64; 3] = [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0];

    /// The molecule from the files that these two surfaces have, with its atoms in `order`.
    fn from_files(
        states: [InBonds; 2],
        way: [f64; 2],
        order: [usize; 3],
        elements: [(&str, f64); 3],
    ) -> Molecule {
        let states = states.map(|state| InBonds { order, ..state });
        let crossing = places(&states[0], [0.0; 2], AXIS);
        let minimum = places(&states[0], way, AXIS);
        let file = |state: &InBonds, x: &[f64]| {
            let (energy, gradient, hessian) = state.at(x, true);
            State {
                energy,
                gradient,
                hessian,
            }
        };
        let (mut names, mut masses) = (vec![String::new(); 3], [0.0; 3]);
        for (place, atom) in order.into_iter().enumerate() {
            names[atom] = elements[place].0.to_string();
            masses[atom] = elements[place].1;
        }
        let well = file(&states[0], &minimum);
        let crossed = states.each_ref().map(|state| file(state, &crossing));
        Molecule::new(
            &masses,
            (names.clone(), minimum, well),
            (names, crossing, crossed),
            None,
        )
        .unwrap()
    }

    /// Also on the line, where the angle has no derivative, and for a bond that is nearly a
    /// parabola.
    #[test]
    fn a_state_in_bonds_has_the_derivatives_of_its_energy() {
        for steepness in [[0.0, 1.1], [0.9 * FLAT, 1.1 * FLAT]] {
            let state = InBonds {
                order: [2, 0, 1],
                fourth: 0.05,
                ..states(steepness)[0]
            };
            for off in [0.0, 1e-3, 0.9] {
                let mut x = places(&state, [0.05, -0.1], AXIS);
                // The first atom of the line moves across it.
                for (k, across) in [1.0, 2.0, 0.0].into_iter().enumerate() {
                    x[6 + k] += off * across;
                }
                let (_, gradient, hessian) = state.at(&x, true);
                let step = 1e-4;
                for i in 0..9 {
                    let moved = [step, -step].map(|step| {
                        let mut x = x.clone();
                        x[i] += step;
                        state.at(&x, false)
                    });
                    let slope = (moved[0].0 - moved[1].0) / (2.0 * step);
                    assert!((slope - gradient[i]).abs() < 1e-7, "{off} {slope}");
                    for j in 0..9 {
                        let second = (moved[0].1[j] - moved[1].1[j]) / (2.0 * step);
                        let found = hessian[9 * i + j];
                        assert!((second - found).abs() < 1e-6, "{off} {second} {found}");
                    }
                }
            }
        }
    }

    /// The order of the atoms in the files and the direction of the line change nothing.
    #[test]
    fn the_files_give_the_bonds_of_the_reactant_back() {
        let steep = [0.6, 1.2];
        for order in [[0, 1, 2], [2, 0, 1]] {
            let molecule = from_files(states(steep), WAY, order, O_C_S);
            let files = molecule.files_on_a_line().unwrap();
            let found = files.steepness();
            let (found, files) = match files.order == order {
                true => (found, files),
                false => ([found[1], found[0]], files),
            };
            for (found, steepness) in found.iter().zip(steep) {
                assert!((found - steepness).abs() < 1e-6, "{found} {steepness}");
            }
            let [reactant, _] = files.states(files.steepness(), Changed::default());
            let way = files.way.map(|way| -way);
            let bottom = reactant.minimum(way.map(|way| 0.9 * way)).unwrap();
            let lengths = [0, 1].map(|i| files.crossing.lengths[i] + bottom[i]);
            let found = reactant.by_lengths(lengths, -1.0, 0.0);
            let bend = found.first[2];
            assert!((bend - files.minimum.bend).abs() < 1e-7, "{bend}");
            for i in 0..2 {
                assert!((bottom[i] - way[i]).abs() < 1e-7, "{bottom:?}");
                let own = found.second[i][i] - files.minimum.constants[i];
                assert!(own.abs() < 1e-6, "{own}");
            }
        }
    }

    /// Equal atoms at both ends have two crossing points, and the surfaces through the files of
    /// one of them do not have the other.
    #[test]
    fn a_rate_in_bonds_counts_the_crossing_points_of_equal_atoms() {
        let (constant, steepness) = (0.6, 0.6_f64);
        // Far enough from each other for two crossing points.
        let way = [-0.02, -0.6];
        let bond = |which: usize| {
            let decay = (steepness * way[which]).exp();
            Morse {
                slope: constant / steepness * decay * (1.0 - decay),
                constant: constant * decay * (2.0 * decay - 1.0),
                steepness,
            }
        };
        let [reactant, product] = states([0.0; 2]);
        let reactant = InBonds {
            lengths: way.map(|way| 2.2 - way),
            bonds: [bond(0), bond(1)],
            between: 0.0,
            along_bonds: [0.5; 2],
            ..reactant
        };
        let product = InBonds {
            lengths: reactant.lengths,
            ..product
        };
        let [one, two] = [["O", "C", "N"], ["O", "C", "O"]].map(|[a, b, c]| {
            let elements = [(a, MASSES[0]), (b, MASSES[1]), (c, MASSES[0])];
            let molecule = from_files([reactant, product], way, [0, 1, 2], elements);
            molecule.thermal_row(600.0, COUPLING)
        });
        for (row, count) in [(&one, 1), (&two, 2)] {
            assert!(row.linear_bonds.is_some(), "{row:?}");
            let channel = &row.channels.as_ref().unwrap()[0];
            assert_eq!(channel.equivalent_crossings, count);
            assert!((channel.rate_per_s.unwrap() / row.rate_per_s.unwrap() - 1.0).abs() < 1e-9);
        }
        let times = two.rate_per_s.unwrap() / one.rate_per_s.unwrap();
        assert!((times - 2.0).abs() < 1e-6, "{times}");
    }

    /// The row on the quadratic surfaces says why it is there.
    #[test]
    fn a_bond_that_is_steeper_than_any_other_keeps_the_quadratic_surface() {
        let steep = 3.3 * BOHR_TO_ANGSTROM;
        let molecule = from_files(states([0.0, steep]), WAY, [0, 1, 2], O_C_S);
        let row = molecule.thermal_row(600.0, COUPLING);
        let quadratic = molecule.thermal(600.0, COUPLING).0;
        assert!(row.linear_bonds.is_none());
        assert_eq!(row.status, "approximate");
        assert_eq!(row.ln_rate, quadratic.ln_rate);
        let warning = row.warning.unwrap();
        let reason = "the bond C-S would need the steepness 3.30 per angstrom";
        assert!(warning.contains(reason), "{warning}");
    }

    /// Both states rise towards longer bonds.
    #[test]
    fn an_inverted_crossing_keeps_the_quadratic_surface() {
        let [reactant, product] = states([0.0, 0.8]);
        for slope in [0.3, 3.0] {
            let slope = slope * reactant.bonds[1].slope;
            let pulled = [
                product.bonds[0],
                Morse {
                    slope,
                    ..product.bonds[1]
                },
            ];
            let product = InBonds {
                bonds: pulled,
                ..product
            };
            let molecule = from_files([reactant, product], WAY, [0, 1, 2], O_C_S);
            let row = molecule.thermal_row(600.0, COUPLING);
            assert!(row.linear_bonds.is_none());
            assert_eq!(row.status, "approximate", "{row:?}");
            let warning = row.warning.unwrap();
            assert!(warning.contains("the crossing is inverted"), "{warning}");
        }
    }

    /// The minimum of the product is above that of the reactant, and its lowest level is 1.1
    /// kcal/mol below. The numbers are from steepest descent at the smallest correlation function
    /// of the quadratic surfaces, computed without the code of this crate.
    #[test]
    fn the_cold_rate_comes_from_the_state_with_the_higher_lowest_level() {
        let flat = |slope: f64, constant: f64| Morse {
            slope,
            constant,
            steepness: 0.0,
        };
        let (height, slope, constant) = (0.010_720_998_462_330_102, 2e-3, 2e-4);
        let between = 0.45 - constant;
        let way = (-slope + f64::sqrt(slope * slope + 2.0 * between * height)) / between;
        let reactant = InBonds {
            order: [0, 1, 2],
            lengths: [2.19, 2.95 + way],
            energy: 0.5 * 0.45 * way * way,
            bonds: [flat(0.0, 1.0), flat(0.45 * way, 0.45)],
            between: 0.0,
            bend: 0.11,
            along_bonds: [0.0; 2],
            fourth: 0.0,
        };
        let product = InBonds {
            bonds: [flat(0.0, 1.0), flat(constant * way - slope, constant)],
            ..reactant
        };
        let states = [reactant, product];
        let file = |state: &InBonds, way: f64| {
            let x = places(&reactant, [0.0, way], AXIS);
            let (energy, gradient, hessian) = state.at(&x, true);
            let state = State {
                energy,
                gradient,
                hessian,
            };
            (x, state)
        };
        let elements = ["O", "C", "S"].map(String::from).to_vec();
        let (minimum, well) = file(&reactant, -way);
        let crossing = places(&reactant, [0.0; 2], AXIS);
        let crossed = states.each_ref().map(|state| file(state, 0.0).1);
        let molecule = Molecule::new(
            &MASSES,
            (elements.clone(), minimum, well),
            (elements, crossing, crossed),
            None,
        )
        .unwrap();
        for (temperature, expected) in [
            (5.0, -131.396),
            (7.0, -126.484),
            (10.0, -122.974),
            (14.0, -107.581),
        ] {
            let (row, _) = molecule.thermal(temperature, COUPLING);
            let found = row.ln_rate.unwrap();
            assert!((found - expected).abs() < 0.3, "{found} {expected}");
        }
    }
}
