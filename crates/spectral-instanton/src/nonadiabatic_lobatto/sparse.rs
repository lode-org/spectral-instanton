//! Rate of a path whose Hessians are too expensive for every node.
//!
//! The Newton iteration of a path needs Hessians only to propose its steps. They come from
//! a model here. It starts with Hessians that the caller already has, for example those at
//! the crossing point or along the path at the last temperature, and learns from the
//! gradients of every step with the symmetric secant update of Bofill (J. Comput. Chem. 15,
//! 1 (1994), doi:10.1002/jcc.540150102). A step costs one gradient at every node. The path
//! is accepted by the gradients of the surfaces, with the same tolerance as with their
//! Hessians.
//!
//! The rate then comes from the Hessians of the surfaces at a few points of the path, see
//! [`lobatto_golden_rule_path_rate`]. The Hessians at every node replace what the model or
//! the interpolation cannot do.

use ndarray::Array2;

use super::guided::{guided_start, Guide};
use super::mesh::{
    assemble_hessian, surface, surface_hessians, weighted_square, LobattoAction, OrbitSamples,
    PanelMesh, SurfaceCalls,
};
use super::newton::{
    find_stationary_path, improve, ActionGradient, DiscreteAction, StationaryPath,
    LARGEST_TOLERANCE,
};
use super::path_hessian::PathHessian;
use super::path_curvature::{sample_path_curvature, Curvature, PanelLength};
use super::start::{search_split, SplitSearch};
use super::{
    lobatto_golden_rule_path_rate, lobatto_golden_rule_rate, prefactor, split_allowed,
    CurvatureSample, LobattoGoldenOptions, LobattoGoldenOrbit, LobattoGoldenRate,
    LobattoGoldenSeed, OrbitCurvature, PathCurvatureOptions, PathPoint,
};
use crate::carried::{bofill, Secant};
use crate::error::{GoldenRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::pes::Pes;
use crate::ward::ward_project_hessian;

/// Order of the Hessians that a search samples after it has failed on those of the caller.
const SEARCH_ORDER: usize = 2;
/// Steps on the Hessians along a path that take it below the tolerance of the search, and
/// the part of this tolerance where they end.
const LAST_STEPS: usize = 4;
const LAST_TOLERANCE: f64 = 0.01;
/// Gradients at every node that one search on a model can take.
const MODEL_SAMPLES: usize = 100;

/// Hessian of one surface at a fraction of the mass-weighted length of its panel from the
/// hop.
#[derive(Debug, Clone)]
pub(crate) struct PlacedHessian {
    pub fraction: f64,
    /// Cartesian and row-major.
    pub hessian: Vec<f64>,
}

/// Hessians near a path, in the order of their fractions. At least one on each panel.
pub(crate) type NearbyHessians = [Vec<PlacedHessian>; 2];

/// Hessian between those of `known`, and the one at the closer end outside of them.
fn between(known: &[PlacedHessian], fraction: f64) -> Vec<f64> {
    let next = known.partition_point(|sample| sample.fraction < fraction);
    let (Some(low), Some(high)) = (next.checked_sub(1).map(|k| &known[k]), known.get(next)) else {
        return known[next.min(known.len() - 1)].hessian.clone();
    };
    let share = (fraction - low.fraction) / (high.fraction - low.fraction);
    let pairs = low.hessian.iter().zip(&high.hessian);
    pairs.map(|(a, b)| a + share * (b - a)).collect()
}

/// Mass-weighted model of the Hessian at one node, and where it was updated last.
struct NodeModel {
    hessian: Vec<f64>,
    place: Vec<f64>,
    gradient: Vec<f64>,
}

/// The action of a path with a model of the surface Hessians at its nodes.
struct ModelAction<'a, 'p, R, P> {
    action: LobattoAction<'a, R, P>,
    start: &'p NearbyHessians,
    /// Largest error of a component of the gradient of a surface.
    noise: f64,
    roots: Vec<f64>,
    nodes: Option<[Vec<NodeModel>; 2]>,
    /// Gradients at every node that the search can take, and what is left of them.
    samples: usize,
    samples_left: usize,
}

impl<'a, 'p, R: Pes, P: Pes> ModelAction<'a, 'p, R, P> {
    fn new(
        action: LobattoAction<'a, R, P>,
        start: &'p NearbyHessians,
        noise: f64,
        samples: usize,
    ) -> Self {
        let roots = action.pair.masses.iter().map(|m| m.sqrt()).collect();
        Self {
            action,
            start,
            noise,
            roots,
            nodes: None,
            samples,
            samples_left: samples,
        }
    }

    fn first_model(
        &self,
        z: &[f64],
        samples: &OrbitSamples,
    ) -> Result<[Vec<NodeModel>; 2], SiError> {
        let (mesh, masses) = (self.action.mesh, &self.action.pair.masses);
        let d = masses.len();
        let panel = |alpha: usize| -> Result<Vec<NodeModel>, SiError> {
            let length = PanelLength::new(mesh, z, masses, alpha)?;
            let rows = samples[alpha].x.chunks_exact(d);
            let slopes = samples[alpha].gradient.chunks_exact(d);
            let mut models = Vec::new();
            for (((element, xi), place), gradient) in
                mesh.nodes(alpha).into_iter().zip(rows).zip(slopes)
            {
                let mut hessian = between(&self.start[alpha], length.fraction(element, xi)?);
                self.weigh(&mut hessian, |value, roots| value / roots);
                models.push(NodeModel {
                    hessian,
                    place: place.to_vec(),
                    gradient: gradient.to_vec(),
                });
            }
            Ok(models)
        };
        Ok([panel(0)?, panel(1)?])
    }

    fn weigh(&self, hessian: &mut [f64], by: impl Fn(f64, f64) -> f64) {
        for (row, a) in hessian.chunks_exact_mut(self.roots.len()).zip(&self.roots) {
            for (value, b) in row.iter_mut().zip(&self.roots) {
                *value = by(*value, a * b);
            }
        }
    }

    /// Learn the change of the gradient since the last update where it is not noise. Returns
    /// whether it did.
    fn learn(&self, node: &mut NodeModel, place: &[f64], gradient: &[f64]) -> bool {
        let d = place.len();
        let step: Vec<f64> = (0..d)
            .map(|a| self.roots[a] * (place[a] - node.place[a]))
            .collect();
        let change: Vec<f64> = (0..d)
            .map(|a| (gradient[a] - node.gradient[a]) / self.roots[a])
            .collect();
        let unexplained = node
            .hessian
            .chunks_exact(d)
            .zip(change.iter().zip(&self.roots))
            .map(|(row, (change, root))| {
                let model: f64 = row.iter().zip(&step).map(|(h, s)| h * s).sum();
                root * (change - model).abs()
            })
            .fold(0.0, f64::max);
        if unexplained <= 2.0 * self.noise {
            return false;
        }
        let size = |gradient: &[f64]| {
            let inverse: Vec<f64> = self.roots.iter().map(|root| root.powi(-2)).collect();
            weighted_square(&inverse, gradient).sqrt()
        };
        let updated = bofill(
            &mut node.hessian,
            &step,
            &change,
            size(&node.gradient),
            size(gradient),
        );
        updated == Secant::Updated
    }

    /// Learn at every node. With `moved` the next change starts at these samples.
    fn learn_all(
        &self,
        nodes: &mut [Vec<NodeModel>; 2],
        samples: &OrbitSamples,
        moved: bool,
    ) -> bool {
        let d = self.roots.len();
        let mut learned = false;
        for (panel, sampled) in nodes.iter_mut().zip(samples) {
            let rows = sampled
                .x
                .chunks_exact(d)
                .zip(sampled.gradient.chunks_exact(d));
            for (node, (place, gradient)) in panel.iter_mut().zip(rows) {
                let updated = self.learn(node, place, gradient);
                if updated && moved {
                    node.place.copy_from_slice(place);
                    node.gradient.copy_from_slice(gradient);
                }
                learned |= updated;
            }
        }
        learned
    }
}

impl<R: Pes, P: Pes> DiscreteAction for ModelAction<'_, '_, R, P> {
    type Samples = OrbitSamples;

    fn period(&self) -> f64 {
        self.action.period()
    }

    fn hbar(&self) -> f64 {
        self.action.hbar()
    }

    fn sample(&mut self, z: &[f64]) -> Result<OrbitSamples, SiError> {
        self.samples_left = self.samples_left.checked_sub(1).ok_or_else(|| {
            SiError::runtime(format!(
                "no path after {} gradients at every node",
                self.samples
            ))
        })?;
        self.action.sample(z)
    }

    fn gradient(&self, z: &[f64], samples: &OrbitSamples) -> ActionGradient {
        self.action.gradient(z, samples)
    }

    fn hessian(&mut self, z: &[f64], samples: &OrbitSamples) -> Result<PathHessian, SiError> {
        let d = self.action.mesh.layout.dim;
        let nodes = match self.nodes.take() {
            Some(mut nodes) => {
                self.learn_all(&mut nodes, samples, true);
                nodes
            }
            None => self.first_model(z, samples)?,
        };
        let masses = &self.action.pair.masses;
        let mut curvatures = [Vec::new(), Vec::new()];
        for ((panel, sampled), hessians) in nodes.iter().zip(samples).zip(&mut curvatures) {
            let rows = sampled
                .x
                .chunks_exact(d)
                .zip(sampled.gradient.chunks_exact(d));
            for (node, (place, gradient)) in panel.iter().zip(rows) {
                let mut hessian = node.hessian.clone();
                self.weigh(&mut hessian, |value, roots| value * roots);
                if self.action.free_cartesian {
                    hessian = ward_project_hessian(place, gradient, masses, &hessian)?;
                }
                hessians.push(hessian);
            }
        }
        self.nodes = Some(nodes);
        assemble_hessian(
            masses,
            self.action.pair.period,
            self.action.mesh,
            z,
            samples,
            &curvatures,
            self.action.free_cartesian,
        )
    }

    fn rigid_basis(&self, z: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        self.action.rigid_basis(z)
    }

    fn learn_from_refused(&mut self, samples: &OrbitSamples) -> bool {
        let Some(mut nodes) = self.nodes.take() else {
            return false;
        };
        let learned = self.learn_all(&mut nodes, samples, false);
        self.nodes = Some(nodes);
        learned
    }

    fn has_exact_hessian(&self) -> bool {
        false
    }
}

/// Hessians of the surfaces at points of a path.
fn surface_samples<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    points: &[PathPoint],
) -> Result<Vec<CurvatureSample>, SiError> {
    let d = pair.masses.len();
    let mut calls = SurfaceCalls::default();
    let mut sample = |point: &PathPoint| {
        let pes = surface(pair, point.surface);
        let (_, gradient, hessians) = surface_hessians(pes, &point.coordinates, d, &mut calls)?;
        Ok(CurvatureSample {
            gradient,
            hessian: hessians.concat(),
        })
    };
    points.iter().map(&mut sample).collect()
}

fn placed(curvature: &OrbitCurvature) -> NearbyHessians {
    [0, 1].map(|alpha| {
        curvature
            .fractions()
            .into_iter()
            .zip(curvature.panel(alpha))
            .map(|(fraction, sample)| PlacedHessian {
                fraction,
                hessian: sample.hessian.clone(),
            })
            .collect()
    })
}

/// The parts of a rate that do not change from one search to the next.
struct Sparse<'a> {
    seed: &'a LobattoGoldenSeed,
    options: &'a LobattoGoldenOptions,
    refinement: &'a PathCurvatureOptions,
    noise: f64,
    /// Gradients at every node that one search on a model can take.
    samples: usize,
    mesh: PanelMesh,
    start: Vec<f64>,
}

impl Sparse<'_> {
    fn action<'b, R, P>(
        &'b self,
        pair: &'b mut DiabaticPair<R, P>,
        calls: SurfaceCalls,
    ) -> LobattoAction<'b, R, P> {
        LobattoAction {
            pair,
            mesh: &self.mesh,
            free_cartesian: self.options.free_cartesian,
            curvature: Curvature::Surface,
            calls,
        }
    }

    /// Stationary path from the start on a model that begins with `nearby`, with or without
    /// a search along the split before the iteration of all variables.
    fn orbit<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        nearby: &NearbyHessians,
        along_split: bool,
        calls: &mut SurfaceCalls,
    ) -> Result<LobattoGoldenOrbit, SiError> {
        let mut newton = self.options.newton();
        let mut z = self.start.clone();
        let mut model =
            ModelAction::new(self.action(pair, *calls), nearby, self.noise, self.samples);
        let mut solve = || {
            let mut search = SplitSearch::default();
            if along_split {
                search = search_split(&mut model, &mut z, self.options.near_seed, &newton)?;
            }
            if search.at_stop.is_some() {
                newton.max_iterations = 0;
            }
            let mut path = find_stationary_path(&mut model, &mut z, None, &newton)?;
            if search.at_stop.is_none() {
                path = self.improved(&mut model, &mut z, path);
            }
            Ok((search, path))
        };
        let solved: Result<_, SiError> = solve();
        *calls = model.action.calls;
        let (search, path) = solved?;
        self.found(pair, z, search, path, *calls)
    }

    /// `path` after the steps to [`LobattoGoldenOptions::newton_goal`].
    fn improved<A: DiscreteAction>(
        &self,
        model: &mut A,
        z: &mut [f64],
        path: StationaryPath<A::Samples>,
    ) -> StationaryPath<A::Samples> {
        match self.options.newton_goal {
            Some(goal) => improve(model, z, path, goal, self.options.min_split),
            None => path,
        }
    }

    fn found<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        z: Vec<f64>,
        search: SplitSearch,
        mut path: StationaryPath<OrbitSamples>,
        calls: SurfaceCalls,
    ) -> Result<LobattoGoldenOrbit, SiError> {
        path.iterations += search.iterations;
        if let Some(resolution) = search.at_stop {
            path.tolerance = path.tolerance.max(resolution).min(LARGEST_TOLERANCE);
        }
        let free = self.options.free_cartesian;
        let mut orbit = LobattoGoldenOrbit::new(pair, self.mesh.clone(), z, path, calls, free)?;
        orbit.beside_stop = search.at_stop.is_some();
        Ok(orbit)
    }

    /// Hessians of the surfaces at a few points of the path `z`.
    fn along<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        z: &[f64],
        samples: &OrbitSamples,
        calls: &mut SurfaceCalls,
    ) -> Result<NearbyHessians, SiError> {
        let (sampled, _) = sample_path_curvature(
            pair,
            &self.mesh,
            z,
            samples,
            SEARCH_ORDER,
            None,
            &mut |pair, points| {
                calls.hessians += points.len();
                surface_samples(pair, points)
            },
        )?;
        Ok(placed(&sampled))
    }

    fn along_start<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        calls: &mut SurfaceCalls,
    ) -> Result<NearbyHessians, SiError> {
        let mut action = self.action(pair, *calls);
        let samples = action.sample(&self.start);
        *calls = action.calls;
        self.along(pair, &self.start, &samples?, calls)
    }

    /// The path after some steps on the Hessians along it.
    ///
    /// A search on a model ends just below its tolerance. The force that it leaves can move
    /// the path far along a soft direction, such as the split between equal wells at low
    /// temperature. The search along the split does not have to follow this valley.
    fn finished<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        orbit: &LobattoGoldenOrbit,
        along: &NearbyHessians,
        calls: &mut SurfaceCalls,
    ) -> Result<LobattoGoldenOrbit, SiError> {
        let mut newton = self.options.newton();
        let mut z = orbit.dofs.clone();
        let mut model =
            ModelAction::new(self.action(pair, *calls), along, self.noise, MODEL_SAMPLES);
        let search = search_split(&mut model, &mut z, self.options.near_seed, &newton);
        let beside_stop = matches!(&search, Ok(search) if search.at_stop.is_some());
        newton.max_iterations = if beside_stop { 0 } else { LAST_STEPS };
        newton.tolerance *= LAST_TOLERANCE;
        let path = find_stationary_path(&mut model, &mut z, None, &newton).map(|mut path| {
            path.tolerance = path.tolerance.max(self.options.newton_tolerance);
            if beside_stop {
                path
            } else {
                self.improved(&mut model, &mut z, path)
            }
        });
        *calls = model.action.calls;
        let (search, mut path) = (search?, path?);
        path.iterations += orbit.iterations();
        self.found(pair, z, search, path, *calls)
    }

    /// [`Self::rate`], for the path after [`Self::finished`] where the first one is too far
    /// from the exact one or too close to a surface without time.
    fn finished_rate<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        orbit: &LobattoGoldenOrbit,
        nearby: &mut NearbyHessians,
        calls: &mut SurfaceCalls,
    ) -> Result<LobattoGoldenRate, SiError> {
        let error = |rate: &LobattoGoldenRate| rate.error.path.max(rate.error.rounding);
        let first = self.rate(pair, orbit, nearby, calls);
        match &first {
            Ok(rate) if error(rate) > self.refinement.tolerance => {}
            Err(SiError::Golden(GoldenRefusal::CoarsePath { .. })) => {
                *nearby = self.along(pair, &orbit.dofs, &orbit.samples, calls)?;
            }
            _ => return first,
        }
        let second = self
            .finished(pair, orbit, nearby, calls)
            .and_then(|orbit| self.rate(pair, &orbit, nearby, calls));
        match (&first, &second) {
            // A refused first path sends the caller to the Hessians at every node.
            (_, Err(_)) => first,
            (Ok(first_rate), Ok(rate)) if error(rate) >= error(first_rate) => first,
            _ => second,
        }
    }

    /// Rate of a path from few Hessians along it, which replace `nearby`.
    fn rate<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        orbit: &LobattoGoldenOrbit,
        nearby: &mut NearbyHessians,
        calls: &mut SurfaceCalls,
    ) -> Result<LobattoGoldenRate, SiError> {
        let sampled = lobatto_golden_rule_path_rate(
            pair,
            orbit,
            self.seed,
            self.options,
            self.refinement,
            &mut |pair, points| {
                calls.hessians += points.len();
                surface_samples(pair, points)
            },
        )?;
        *nearby = placed(&sampled.curvature);
        Ok(sampled.rate)
    }
}

/// How [`lobatto_golden_rule_sparse_rate`] looks for its path.
#[derive(Clone, Copy)]
pub(crate) enum SparseSearch<'a> {
    /// With every search that there is.
    Full,
    /// With one search that takes at most this number of gradients at every node.
    Short(usize),
    /// Next to this path. Only the iteration of all variables is tried, because a search can leave
    /// this path for another one.
    Near(&'a Guide<'a>),
}

/// [`lobatto_golden_rule_rate`] with few Hessians of the surfaces.
///
/// `nearby` are Hessians close to the path, and those along the path replace them. `noise`
/// is the error of a component of a gradient of the surfaces.
pub(crate) fn lobatto_golden_rule_sparse_rate<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    refinement: &PathCurvatureOptions,
    nearby: &mut NearbyHessians,
    noise: f64,
    search: SparseSearch<'_>,
) -> Result<LobattoGoldenRate, SiError> {
    options.validate()?;
    let guide = match search {
        SparseSearch::Near(guide) => Some(guide),
        _ => None,
    };
    let mesh = options.mesh(pair.masses.len())?;
    let sparse = Sparse {
        seed,
        options,
        refinement,
        noise,
        samples: match search {
            SparseSearch::Short(samples) => samples,
            _ => MODEL_SAMPLES,
        },
        start: match guide {
            Some(guide) => guided_start(&mesh, guide, seed.tau),
            None => mesh.seed(seed, pair.period, 0.0)?,
        },
        mesh,
    };
    let trace = options.newton().trace;
    let mut calls = SurfaceCalls::default();
    // The iteration of all variables is the shorter way from a start that is close. The
    // Hessians of the caller can be too far away for both ways.
    for (own, along_split) in [(false, false), (false, true), (true, true)] {
        let found = if own {
            sparse
                .along_start(pair, &mut calls)
                .and_then(|along| sparse.orbit(pair, &along, along_split, &mut calls))
        } else if guide.is_some()
            || along_split
            || split_allowed(seed.tau, pair.period, options.min_split)
        {
            sparse.orbit(pair, nearby, along_split, &mut calls)
        } else {
            continue;
        };
        let rate = match &found {
            Ok(orbit) => sparse.finished_rate(pair, orbit, nearby, &mut calls),
            Err(error) => Err(error.clone()),
        };
        match (rate, found) {
            (Ok(mut rate), _) => {
                rate.calls = calls;
                return Ok(rate);
            }
            (Err(SiError::PathCurvature(refusal)), Ok(orbit)) => {
                if let Some(label) = trace {
                    eprintln!("[{label}] the Hessians at every node are needed: {refusal}");
                }
                return prefactor(pair, &orbit, seed, options, Curvature::Surface, calls);
            }
            (Err(error), Ok(_)) if !matches!(error, SiError::Golden(_)) => return Err(error),
            (Err(error), _) => {
                if let Some(label) = trace {
                    eprintln!("[{label}] no path on the model: {error}");
                }
                if !matches!(search, SparseSearch::Full) {
                    return Err(error);
                }
                if matches!(error, SiError::Golden(GoldenRefusal::CoarsePath { .. })) {
                    break;
                }
            }
        }
    }
    let mut rate = lobatto_golden_rule_rate(pair, seed, options)?;
    rate.calls += calls;
    Ok(rate)
}

/// The path that one search from `seed` finds with at most `samples` gradients at every node, on
/// a model that begins with `nearby`. It takes no Hessians.
pub(crate) fn lobatto_golden_rule_short_path<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    nearby: &NearbyHessians,
    noise: f64,
    samples: usize,
) -> Result<LobattoGoldenOrbit, SiError> {
    options.validate()?;
    let mesh = options.mesh(pair.masses.len())?;
    let sparse = Sparse {
        seed,
        options,
        refinement: &PathCurvatureOptions::default(),
        noise,
        samples,
        start: mesh.seed(seed, pair.period, 0.0)?,
        mesh,
    };
    sparse.orbit(pair, nearby, false, &mut SurfaceCalls::default())
}
