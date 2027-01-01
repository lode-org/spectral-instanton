//! Paths that were refused for their unstable fluctuations.
//!
//! A search that does not find a path goes on with other Hessians, other starts and finer
//! elements. A path that is found and has the wrong number of unstable fluctuations is
//! something else: every further search that ends on it gives the same refusal. So a search
//! that meets such a path again is over, and other starts can still lead to other paths.
//!
//! On engines a search that finds no path leaves the refusal open, because it can miss one by the
//! noise or by its few Hessians. On files every step has the exact derivatives. There the search
//! next to the harmonic path often finds nothing on any mesh, and only another path leaves the
//! refusal open.
//!
//! The memory belongs to one pair of surfaces. A shift of the energy of one of them changes
//! the paths, and needs a memory of its own.

use rgsafemath_core::blue_norm2;

use super::LobattoGoldenOrbit;
use crate::error::{GoldenRefusal, SiError};

/// Largest difference of two searches for one path: of its places by the distance between
/// the hop and the farther turning point, of its split by the period, and of `S / hbar`. Two
/// searches differ by less than 1e-3, 1e-5 and 1e-7, also on other elements. A larger limit
/// for the split and the action leaves room for engines with noise. A path with a soft
/// motion can differ by more than the limit, and then the search goes on.
const SAME_PLACE: f64 = 1e-2;
const SAME_SPLIT: f64 = 1e-3;
const SAME_ACTION: f64 = 1e-3;

/// What tells one path from another one.
#[derive(Debug, Clone)]
struct Trace {
    period: f64,
    /// Time on the reactant by the period.
    split: f64,
    /// `S / hbar`.
    action: f64,
    /// Distance between the hop and the farther turning point.
    size: f64,
    /// The hop and both turning points, by numbers that a turn or a shift of the whole path
    /// does not change where the surfaces do not change by it either.
    places: Vec<f64>,
}

impl Trace {
    fn of(orbit: &LobattoGoldenOrbit, free_cartesian: bool) -> Self {
        let ends = [orbit.turning_reactant(), orbit.turning_product()];
        Self::new(
            orbit.period,
            orbit.tau() / orbit.period,
            orbit.action() / orbit.hbar,
            [orbit.hop(), ends[0], ends[1]],
            free_cartesian,
        )
    }

    fn new(period: f64, split: f64, action: f64, places: [&[f64]; 3], free: bool) -> Self {
        let distance = |a: &[f64], b: &[f64]| {
            let apart: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
            blue_norm2(&apart)
        };
        let [hop, ends @ ..] = places;
        let size = ends
            .map(|end| distance(hop, end))
            .into_iter()
            .fold(0.0, f64::max);
        let coordinates = places.concat();
        let places = if free {
            // The distances between all atoms at the three places have the turn between two of
            // these places too.
            let atoms: Vec<&[f64]> = coordinates.chunks_exact(3).collect();
            let pairs = (0..atoms.len()).flat_map(|i| (0..i).map(move |j| (i, j)));
            pairs.map(|(i, j)| distance(atoms[i], atoms[j])).collect()
        } else {
            coordinates
        };
        Self {
            period,
            split,
            action,
            size,
            places,
        }
    }

    fn is(&self, other: &Self) -> bool {
        let farthest = self
            .places
            .iter()
            .zip(&other.places)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        self.period == other.period
            && self.places.len() == other.places.len()
            && (self.split - other.split).abs() <= SAME_SPLIT
            && (self.action - other.action).abs() <= SAME_ACTION
            && farthest <= SAME_PLACE * self.size.min(other.size)
    }
}

#[derive(Debug, Clone)]
struct Refused {
    trace: Trace,
    /// Unstable fluctuations that are even and odd about the turning points.
    unstable: [usize; 2],
    elements: usize,
}

impl Refused {
    fn of(orbit: &LobattoGoldenOrbit, unstable: [usize; 2], free_cartesian: bool) -> Self {
        Self {
            trace: Trace::of(orbit, free_cartesian),
            unstable,
            elements: orbit.mesh.shares.iter().map(Vec::len).sum(),
        }
    }
}

/// The paths that were refused so far on one pair of surfaces.
#[derive(Debug, Clone, Default)]
pub(crate) struct RefusedPaths {
    paths: Vec<Refused>,
    /// Searches since [`Self::begin`] that ended on a path which a coarser mesh has refused
    /// too, and whether any other one failed.
    confirmed: usize,
    open: bool,
    /// Whether the last failed search ended on such a path.
    last_confirmed: bool,
    /// Periods at which finer elements do not help, with the refusal.
    settled: Vec<(f64, SiError)>,
}

impl RefusedPaths {
    /// Whether the search that found `orbit` with these `unstable` fluctuations is over,
    /// because the same path was refused for the same ones before.
    pub(super) fn meets(
        &mut self,
        orbit: &LobattoGoldenOrbit,
        unstable: [usize; 2],
        free_cartesian: bool,
    ) -> bool {
        self.knows(Refused::of(orbit, unstable, free_cartesian))
    }

    fn knows(&mut self, found: Refused) -> bool {
        let known = self
            .paths
            .iter()
            .filter(|known| known.unstable == found.unstable && known.trace.is(&found.trace));
        let Some(coarsest) = known.map(|known| known.elements).min() else {
            self.paths.push(found);
            return false;
        };
        self.confirmed += usize::from(coarsest < found.elements);
        true
    }

    /// The result of one `search`. One that fails in another way than by a path that a
    /// coarser mesh has refused too leaves the refusal open.
    pub(super) fn during<T>(
        &mut self,
        search: impl FnOnce(&mut Self) -> Result<T, SiError>,
    ) -> Result<T, SiError> {
        let before = self.confirmed;
        let found = search(self);
        if found.is_err() {
            self.last_confirmed = self.confirmed > before;
            self.open |= !self.last_confirmed;
        }
        found
    }

    /// The result of one search on files, with the path that it found and why this one has no
    /// rate. One without a path does not leave the refusal open.
    pub(super) fn record(
        &mut self,
        found: Option<(&LobattoGoldenOrbit, Option<&SiError>)>,
        free_cartesian: bool,
    ) {
        self.ends(found.map(|(orbit, error)| match error {
            Some(SiError::Golden(GoldenRefusal::OrbitIndex { even, odd })) => {
                Some(Refused::of(orbit, [*even, *odd], free_cartesian))
            }
            _ => None,
        }));
    }

    /// [`Self::record`] by the refused path, which is `Some(None)` for a path that is not refused
    /// for its fluctuations.
    fn ends(&mut self, found: Option<Option<Refused>>) {
        let before = self.confirmed;
        let another = found.is_some();
        if let Some(refused) = found.flatten() {
            self.knows(refused);
        }
        self.last_confirmed = self.confirmed > before;
        self.open |= another && !self.last_confirmed;
    }

    /// Starts the searches on one mesh.
    pub fn begin(&mut self) {
        self.confirmed = 0;
        self.open = false;
        self.last_confirmed = false;
    }

    /// Keeps `refusal` for this `period` when the last search since [`Self::begin`] confirmed
    /// that of a coarser mesh and none of them left it open. Returns whether it does.
    pub fn settle(&mut self, period: f64, refusal: &SiError) -> bool {
        let settles = self.last_confirmed && !self.open;
        if settles {
            self.keep(period, refusal);
        }
        settles
    }

    /// Keeps `refusal` for this `period`, whatever the searches found.
    pub fn keep(&mut self, period: f64, refusal: &SiError) {
        self.settled.push((period, refusal.clone()));
    }

    /// The refusal at this `period` that finer elements do not change.
    pub fn settled(&self, period: f64) -> Option<SiError> {
        let mut settled = self.settled.iter();
        settled
            .find(|(own, _)| *own == period)
            .map(|(_, refusal)| refusal.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PERIOD: f64 = 300.0;

    /// A path of two atoms with its hop and turning points at these distances between them.
    fn path(hop: f64, reactant: f64, product: f64) -> Trace {
        let atoms = |apart: f64| [0.0, 0.0, 0.0, apart, 0.0, 0.0];
        let places = [atoms(hop), atoms(reactant), atoms(product)];
        Trace::new(
            PERIOD,
            0.3,
            12.0,
            places.each_ref().map(|at| at.as_slice()),
            true,
        )
    }

    fn refusal() -> SiError {
        SiError::Golden(crate::error::GoldenRefusal::OrbitIndex { even: 1, odd: 0 })
    }

    fn refused(trace: &Trace, elements: usize) -> Refused {
        Refused {
            trace: trace.clone(),
            unstable: [1, 0],
            elements,
        }
    }

    fn search(paths: &mut RefusedPaths, trace: &Trace, elements: usize) {
        let failed: Result<(), _> = paths.during(|paths| {
            // The first find goes on to a second one.
            if !paths.knows(refused(trace, elements)) {
                paths.knows(refused(trace, elements));
            }
            Err(refusal())
        });
        assert!(failed.is_err());
    }

    #[test]
    fn paths_with_close_hops_are_not_the_same_path() {
        let first = path(2.0, 1.8, 2.1);
        assert!(first.is(&path(2.0 + 1e-5, 1.8 - 1e-5, 2.1)));
        // The same hop, with a turning point at another place on either surface.
        assert!(!first.is(&path(2.0 + 1e-5, 1.79, 2.1)));
        assert!(!first.is(&path(2.0 + 1e-5, 1.8, 2.11)));
        // The same places, passed in another time, with another action, or at another
        // temperature.
        for other in [
            Trace {
                split: 0.31,
                ..first.clone()
            },
            Trace {
                action: 12.01,
                ..first.clone()
            },
            Trace {
                period: PERIOD + 1.0,
                ..first.clone()
            },
        ] {
            assert!(!first.is(&other), "{other:?}");
        }
    }

    #[test]
    fn a_turned_path_is_the_same_only_without_a_fixed_frame() {
        let along_x = [
            [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.8, 0.0, 0.0],
        ];
        let along_y = [
            [1.0, 0.0, 0.0, 1.0, 2.0, 0.0],
            [1.0, 0.0, 0.0, 1.0, 1.8, 0.0],
        ];
        let of = |at: &[[f64; 6]; 2], free| {
            Trace::new(
                PERIOD,
                0.3,
                12.0,
                [&at[0][..], &at[1][..], &at[1][..]],
                free,
            )
        };
        assert!(of(&along_x, true).is(&of(&along_y, true)));
        assert!(!of(&along_x, false).is(&of(&along_y, false)));
        // The distances at each place are the same when only the turning points are turned.
        let bent = [along_x[0], along_y[1]];
        assert!(!of(&along_x, true).is(&of(&bent, true)));
    }

    #[test]
    fn only_a_path_that_a_coarser_mesh_refused_settles_the_refusal() {
        let [first, second] = [path(2.0, 1.8, 2.1), path(2.0, 1.7, 2.1)];
        let mut paths = RefusedPaths::default();
        paths.begin();
        search(&mut paths, &first, 4);
        assert!(!paths.settle(PERIOD, &refusal()));

        // One of the two starts on the finer mesh leads to another path.
        paths.begin();
        search(&mut paths, &first, 8);
        search(&mut paths, &second, 8);
        assert!(!paths.settle(PERIOD, &refusal()));
        assert!(paths.settled(PERIOD).is_none());

        paths.begin();
        search(&mut paths, &first, 12);
        search(&mut paths, &second, 12);
        assert!(paths.settle(PERIOD, &refusal()));
        assert!(paths.settled(PERIOD).is_some());
        assert!(paths.settled(PERIOD + 1.0).is_none());
    }

    #[test]
    fn a_search_without_a_path_leaves_the_refusal_open() {
        let first = path(2.0, 1.8, 2.1);
        let mut paths = RefusedPaths::default();
        search(&mut paths, &first, 4);
        paths.begin();
        search(&mut paths, &first, 8);
        let failed: Result<(), _> = paths.during(|_| Err(SiError::runtime("no path")));
        assert!(failed.is_err());
        assert!(!paths.settle(PERIOD, &refusal()));
    }

    #[test]
    fn on_files_only_another_path_leaves_the_refusal_open() {
        let [first, second] = [path(2.0, 1.8, 2.1), path(2.0, 1.7, 2.1)];
        let settles = |searches: &[Option<Option<&Trace>>]| {
            let mut paths = RefusedPaths::default();
            paths.begin();
            paths.ends(Some(Some(refused(&first, 4))));
            assert!(!paths.settle(PERIOD, &refusal()));
            paths.begin();
            for found in searches {
                paths.ends(found.map(|path| path.map(|path| refused(path, 8))));
            }
            paths.settle(PERIOD, &refusal())
        };
        let (nothing, known) = (None, Some(Some(&first)));
        assert!(settles(&[nothing, known]));
        assert!(settles(&[known, nothing, known]));
        // The refusal of the row is that of the last search.
        assert!(!settles(&[known, nothing]));
        assert!(!settles(&[nothing]));
        // Another refused path, or one that counts or has another fault.
        assert!(!settles(&[Some(Some(&second)), known]));
        assert!(!settles(&[Some(None), known]));
    }
}
