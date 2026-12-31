//! Rates from files whose reactant is not harmonic between its minimum and the crossing point.
//!
//! The quadratic surfaces of a rate from files are those of the crossing point. Where the file of
//! the minimum says that the reactant gets steeper or softer on the way, the instanton is searched
//! again on two surfaces through both files, see [`Ends`]. The first one gives the rate, and what
//! the files leave open goes into the error. Where the reactant gets softer by more than the files
//! can tell, the rate stays that of the quadratic surfaces, with their distance in its error.

use super::nearest_image::nearest_order;
use super::*;
use crate::golden_workflow::both_ends::{Between, Compared, Ends, LARGEST_BETWEEN};
use crate::golden_workflow::turning::InFrame;

/// Points of one surface through both files after which the search for its instanton ends. A usual
/// one takes 100 to 1000 points of both surfaces, and the longest of twelve that were counted took
/// 10500. One of 1108 molecules reaches the limit, and no other one has another row by it. Without
/// an end some of those without a rate go on for a quarter of an hour.
const MOST_POINTS: usize = 20_000;

/// A reactant that has other second derivatives at its minimum than at the crossing point.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct AnharmonicReactant {
    /// `ln k` of the instanton on the quadratic surfaces of the crossing point.
    pub ln_rate_of_quadratic_surfaces: f64,
    /// `ln k` on the surface through both files, with the levels of the reactant there. `None`
    /// where that surface or the one that checks it has no instanton.
    pub ln_rate_through_both_files: Option<f64>,
    /// Error of that rate by what the files do not say about the way between them.
    pub ln_error_between_files: Option<f64>,
    /// Which of the two rates the row has.
    pub is_through_both_files: bool,
}

/// Why a row stays on the quadratic surfaces of the crossing point.
enum Kept {
    /// The reactant gets softer by more than the files can tell.
    TooSoft,
    /// The path goes on behind the crossing point.
    Inverted,
    /// One of the two surfaces through both files has no rate.
    NoRate(String),
}

/// The same with what the row says about it.
pub(super) struct Joined {
    pub record: AnharmonicReactant,
    /// Whether the reactant gets softer on the whole.
    is_softer: bool,
    /// `None` where the row has the rate through both files.
    kept: Option<Kept>,
    has_error: bool,
    /// The path on the quadratic surfaces, where the row has another one.
    pub before: Option<LobattoGoldenRate>,
}

impl Joined {
    /// Whether the files leave open too much for a rate that is `ok`.
    pub fn is_open(&self) -> bool {
        let error = self.record.ln_error_between_files;
        self.kept.is_some() || !error.is_some_and(|error| error < LARGEST_BETWEEN)
    }

    pub fn warning(&self) -> Option<String> {
        if !self.is_open() {
            return None;
        }
        let changes = match (&self.kept, self.is_softer) {
            (Some(Kept::TooSoft), _) => "softer, at least in one direction,",
            (_, true) => "softer",
            (_, false) => "steeper",
        };
        let way = format!(
            "the files of the minimum and of the crossing point show that the reactant gets \
             {changes} on the way between them"
        );
        let AnharmonicReactant {
            ln_rate_of_quadratic_surfaces: before,
            ln_rate_through_both_files: found,
            ln_error_between_files: between,
            ..
        } = self.record;
        let [change, between] =
            [found.map(|found| found - before), between].map(|known| known.unwrap_or(f64::NAN));
        let because = match &self.kept {
            None => {
                return Some(format!(
                    "{way}. The rate is that of a surface through both of them, which changes ln k \
                     by {change:+.2}, and what the files leave open counts {between:.2} in its error"
                ));
            }
            Some(Kept::TooSoft) => "they do not say how far it goes on so",
            Some(Kept::Inverted) => {
                "its path goes on behind the crossing point, where a surface through both of them \
                 is not tested"
            }
            Some(Kept::NoRate(reason)) => {
                return Some(format!(
                    "{way}. The rate is that of the quadratic surfaces of the crossing point, and \
                     it has no error, because a surface through both files has no rate to compare \
                     it with: {reason}"
                ));
            }
        };
        let counts = match self.has_error {
            true => "which counts in the error",
            false => "and the error is not known",
        };
        Some(format!(
            "{way}, and {because}. The rate is that of the quadratic surfaces of the crossing \
             point. A surface through both files gives one that is {change:+.2} away in ln k, \
             {counts}"
        ))
    }
}

/// A surface through both files and how many points of it the search for its path had.
pub(super) struct Searched {
    surface: Between,
    points: Cell<usize>,
}

impl Searched {
    fn is_over(&self) -> bool {
        self.points.get() > MOST_POINTS
    }

    fn refusal() -> SiError {
        SiError::runtime(format!(
            "the search for its path is not over at its limit of {MOST_POINTS} points"
        ))
    }
}

/// A surface between the files on the molecule that is turned onto its crossing point.
pub(super) struct BetweenFiles<'a> {
    channel: &'a Channel<'a>,
    searched: &'a Searched,
}

impl InFrame for BetweenFiles<'_> {
    fn frame(&self) -> &Frame {
        &self.channel.frame
    }

    fn local(&self, moved: &[f64], second: bool) -> (f64, Vec<f64>, Vec<f64>) {
        let channel = self.channel;
        let surface = &self.searched.surface;
        let roots: Vec<f64> = channel.masses.iter().map(|mass| mass.sqrt()).collect();
        let weighted: Vec<f64> = moved.iter().zip(&roots).map(|(x, root)| x * root).collect();
        let from_crossing = channel.along_internal(&weighted);
        let from_minimum: Vec<f64> = (from_crossing.iter().zip(&surface.way))
            .map(|(x, way)| x + way)
            .collect();
        let (energy, slope, hessian) = surface.at(&from_minimum, second);
        let internal = &channel.split.internal;
        let (d, n) = internal.dim();
        let gradient = (internal.rows().into_iter().zip(&roots))
            .map(|(row, root)| root * exact_dot_f64(&row.to_vec(), &slope))
            .collect();
        if !second {
            return (energy, gradient, Vec::new());
        }
        // The rows of the internal coordinates with the roots of the masses.
        let rows: Vec<f64> = (internal.rows().into_iter().zip(&roots))
            .flat_map(|(row, root)| row.iter().map(|x| root * x).collect::<Vec<_>>())
            .collect();
        let half: Vec<f64> = (rows.chunks_exact(n))
            .flat_map(|row| hessian.chunks_exact(n).map(|own| exact_dot_f64(own, row)))
            .collect();
        let full = (0..d * d).map(|cell| {
            let [i, j] = [cell / d, cell % d].map(|k| k * n..(k + 1) * n);
            exact_dot_f64(&half[i], &rows[j])
        });
        (energy, gradient, full.collect())
    }

    fn ask_for(&self, more: usize) -> Result<(), SiError> {
        let points = &self.searched.points;
        points.set(points.get().saturating_add(more));
        if self.searched.is_over() {
            return Err(Searched::refusal());
        }
        Ok(())
    }
}

impl<'a> Channel<'a> {
    /// The reactant on the molecule in space.
    pub(super) fn reactant_in_space(&self) -> Box<dyn InFrame + '_> {
        match &self.between {
            Some(searched) => Box::new(BetweenFiles {
                channel: self,
                searched,
            }),
            None => Box::new(self.turning(0)),
        }
    }

    /// The reactant of the files at both ends. `None` where these have another number of
    /// vibrations, and where the minimum cannot be turned onto the crossing point.
    fn ends(&self) -> Option<Ends> {
        let molecule = self.molecule;
        let [minimum, crossing] = self.moments.map(|moment| moment.is_some());
        if molecule.engines.is_some() || minimum != crossing {
            return None;
        }
        let [own, masses] = [&molecule.masses_amu, &self.kind.masses];
        let order = nearest_order(
            &molecule.elements,
            [&molecule.minimum, own],
            [&molecule.crossing, masses],
        );
        let (place, state) = match order {
            Some(image) => {
                let State {
                    energy,
                    gradient,
                    hessian,
                } = &molecule.reactant;
                let state = State {
                    energy: *energy,
                    gradient: image.of_vector(gradient),
                    hessian: image.of_hessian(hessian),
                };
                (image.of_vector(&molecule.minimum), state)
            }
            None if own == masses => (molecule.minimum.clone(), molecule.reactant.clone()),
            None => return None,
        };
        let (minimum, local) = self.reduced(&place, &state)?;
        let [crossing, _] = &self.internal;
        Some(Ends {
            way: minimum.iter().map(|x| -x).collect(),
            energy: crossing.energy,
            slope: crossing.gradient.clone(),
            hessians: [local.hessian, crossing.hessian.clone()],
        })
    }

    /// The instanton between the product of this channel and another reactant.
    fn instanton_on(
        &self,
        surface: Between,
        start: &LobattoGoldenRate,
        beta: f64,
        coupling: f64,
    ) -> Result<LobattoGoldenRate, SiError> {
        let own = Self {
            between: Some(Searched {
                surface,
                points: Cell::new(0),
            }),
            ..Self::new(self.molecule, self.kind, self.rotation)?
        };
        let is_over = || own.between.as_ref().is_some_and(Searched::is_over);
        let found = instanton(&own, beta, coupling).or_else(|error| {
            if is_over() {
                return Err(error);
            }
            *own.refused.borrow_mut() = RefusedPaths::default();
            *own.last.borrow_mut() = Some((beta, Start::of_path(start, beta)));
            instanton(&own, beta, coupling).map_err(|_| error)
        });
        if is_over() {
            return Err(Searched::refusal());
        }
        found
    }

    /// What the order of the minima and of the lowest levels leaves open in a rate on this path of
    /// a surface through both files.
    fn choice_of_path(&self, path: &LobattoGoldenRate, beta: f64) -> f64 {
        let highest = self.internal.iter().filter_map(Quadratic::frequencies);
        let highest = (highest.flatten())
            .chain(self.molecule.frequencies.iter().copied())
            .fold(0.0, f64::max);
        self.shift_from_minimum().map_or(0.0, |(_, shift)| {
            let times = [beta, path.orbit.tau()];
            CHOICE_OF_PATH.min(between_paths(shift, times, path.tau_curvature, highest))
        })
    }

    /// The product above the minimum of the reactant, and the shift by the zero-point energies
    /// where these change the order.
    pub(super) fn shift_from_minimum(&self) -> Option<(f64, f64)> {
        if !is_normal(start_share(self.normal().1)) {
            return None;
        }
        let product = &self.internal[1];
        let zero_point = |frequencies: &[f64]| 0.5 * exact_sum_f64(frequencies);
        let shift = zero_point(&product.frequencies()?) - zero_point(&self.molecule.frequencies);
        let energy = product.bottom()?.1;
        changes_order(energy, shift).then_some((energy, shift))
    }

    /// Takes the rate of `solved` from a surface through both files where these belong to no
    /// harmonic one.
    pub(super) fn join_the_files(
        &self,
        solved: &mut Solved,
        beta: f64,
        coupling: f64,
        cost: &mut Cost,
    ) -> Result<(), SiError> {
        let Some(ends) = self.ends() else {
            return Ok(());
        };
        let Some(compared) = ends.compare(beta)? else {
            return Ok(());
        };
        if compared.are_one_surface() {
            return Ok(());
        }
        let mut joined = Joined {
            record: AnharmonicReactant {
                ln_rate_of_quadratic_surfaces: solved.log,
                ln_rate_through_both_files: None,
                ln_error_between_files: None,
                is_through_both_files: false,
            },
            is_softer: compared.is_softer(),
            kept: None,
            has_error: false,
            before: None,
        };
        let mut on = |surface: Between| {
            let path = self.instanton_on(surface, &solved.path, beta, coupling)?;
            cost.gradients += path.calls.gradients;
            cost.hessians += path.calls.hessians;
            Ok::<_, SiError>(path)
        };
        let paths = on(ends.by_directions(&compared)).and_then(|path| {
            let other = on(ends.by_line(&compared))?;
            Ok((path, other))
        });
        let errors = solved.error.zip(solved.path.error.total());
        match paths {
            Err(error) => {
                joined.kept = Some(Kept::NoRate(error.to_string()));
                solved.error = None;
            }
            Ok((path, other)) => {
                self.take(solved, &mut joined, errors, (path, &other), &compared, beta);
            }
        }
        joined.has_error = solved.error.is_some();
        solved.joined = Some(joined);
        Ok(())
    }

    fn take(
        &self,
        solved: &mut Solved,
        joined: &mut Joined,
        errors: Option<(f64, f64)>,
        (path, other): (LobattoGoldenRate, &LobattoGoldenRate),
        compared: &Compared,
        beta: f64,
    ) {
        let change = path.log_rate_times_zr - solved.path.log_rate_times_zr + compared.of_levels;
        let between = compared.error(path.log_rate_times_zr - other.log_rate_times_zr)
            + self.choice_of_path(&path, beta);
        // All other errors are those of the row.
        let error = errors.zip(path.error.total());
        let error = error.map(|((row, before), own)| (row - before).max(0.0) + own + between);
        let error = error.filter(|error| error.is_finite());
        joined.record.ln_rate_through_both_files = Some(solved.log + change);
        joined.record.ln_error_between_files = Some(between);
        // A surface through both files is not tested for a path that goes on behind the crossing.
        joined.kept = if compared.is_too_soft() {
            Some(Kept::TooSoft)
        } else {
            solved.is_inverted().then_some(Kept::Inverted)
        };
        if joined.kept.is_some() {
            solved.error = (solved.error.zip(error)).map(|(row, own)| row + own + change.abs());
            return;
        }
        joined.record.is_through_both_files = true;
        solved.log += change;
        solved.error = error;
        joined.before = Some(std::mem::replace(&mut solved.path, path));
    }
}

#[cfg(test)]
impl Molecule {
    /// The row of a temperature whose reactant stays the quadratic surface of the crossing point,
    /// for what belongs to these surfaces alone. The printed row says that rate too.
    pub(in crate::golden_workflow) fn quadratic_row(
        &self,
        temperature: f64,
        coupling: f64,
    ) -> GoldenRecord {
        let quadratic = self.row_of_paths(temperature, coupling, [true, false]).0;
        let printed = self.thermal_row(temperature, coupling);
        let channels = [&quadratic, &printed].map(|row| row.channels.iter().flatten());
        let [own, shown] = channels;
        for (own, shown) in own.zip(shown) {
            let ways = own.equivalent_crossings as f64 / own.wells_at_a_crossing as f64;
            let ways = ln_certified(ways);
            let own = own.rate_per_s.map(ln_certified);
            let known = match &shown.anharmonic_reactant {
                Some(both) => {
                    let is_ok = printed.status == "ok";
                    assert!(!is_ok || both.is_through_both_files, "{both:?}");
                    Some(both.ln_rate_of_quadratic_surfaces + ways)
                }
                None => shown.rate_per_s.map(ln_certified),
            };
            let apart = own.zip(known).map(|(own, known)| (own - known).abs());
            assert!(apart.is_none_or(|apart| apart < 1e-6), "{own:?} {known:?}");
        }
        quadratic
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joined(kept: Option<Kept>, found: Option<f64>, between: Option<f64>) -> Joined {
        Joined {
            record: AnharmonicReactant {
                ln_rate_of_quadratic_surfaces: 20.0,
                ln_rate_through_both_files: found,
                ln_error_between_files: between,
                is_through_both_files: kept.is_none(),
            },
            is_softer: false,
            kept,
            has_error: found.is_some(),
            before: None,
        }
    }

    #[test]
    fn a_row_says_why_its_reactant_is_open() {
        let near = joined(None, Some(20.2), Some(0.1));
        assert!(!near.is_open() && near.warning().is_none());

        let far = joined(None, Some(23.0), Some(0.6)).warning().unwrap();
        assert!(
            far.contains("gets steeper") && far.contains("+3.00"),
            "{far}"
        );
        let soft = joined(Some(Kept::TooSoft), Some(19.5), Some(0.1));
        assert!(soft.is_open());
        let soft = soft.warning().unwrap();
        assert!(soft.contains("softer") && soft.contains("-0.50"), "{soft}");

        let reason = "the two surfaces do not cross".to_string();
        let without = joined(Some(Kept::NoRate(reason)), None, None);
        assert!(without.is_open());
        let without = without.warning().unwrap();
        assert!(without.contains("it has no error"), "{without}");
        assert!(
            without.ends_with("the two surfaces do not cross"),
            "{without}"
        );
    }
}
