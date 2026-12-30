//! Intersystem crossing of molecules on ORCA surfaces.
//!
//! A ladder goes down in temperature and starts every path from the one before.
//! A path is solved on a fit of the energies and gradients of ORCA and accepted
//! by the gradients of ORCA. The curvature along it comes from ORCA Hessians at a
//! few of its points.
//!
//! At a low temperature the path can leave a mirror plane of the crossing point. It
//! then has an image with the same rate, and the rate of the reaction counts both. It
//! has a rate only when its action lies far enough below the one of the path that
//! keeps the plane.

use std::fs;
use std::path::{absolute, Path, PathBuf};
use std::sync::Arc;

use clap::{Args, ValueEnum};
use serde_json::{json, Map, Value};

use spectral_instanton::dft::AU_TIME_S;
use spectral_instanton::units::KB_HARTREE;
use spectral_instanton::{
    lobatto_golden_rule_broken_orbit, lobatto_golden_rule_path_rate,
    lobatto_golden_rule_surrogate_orbit, na_tst_and_wc_rate, CrossingPoint, CurvatureLevel,
    CurvatureSample, DiabaticPair, GoldenRefusal, GpCurvaturePes, HillPolicy, LobattoGoldenOptions,
    LobattoGoldenOrbit, LobattoGoldenRate, LobattoGoldenSeed, LobattoSurrogateOptions, NaTstWcRate,
    OrbitCurvature, PathCurvatureOptions, PathCurvatureRate, PathCurvatureRefusal, PathHessians,
    PathPoint, Pes, Phase, ReactantCheck, ReactantWell, RefitPolicy, SiError, SurfaceCalls,
};

use crate::orca::{
    evaluate, gap_after_translation, spin_orbit_coupling, Anchor, Orca, OrcaPoint, OrcaSurface,
    Resources, Task, METHOD, SAME_GEOMETRY,
};
use crate::output::write_record;
use crate::symmetry::Symmetry;
use crate::BenchError;
use rgsafemath_core::{exp_certified, hypot_certified};

const HARTREE_IN_KCAL_MOL: f64 = 627.509_474_063_1;
const WAVENUMBER_IN_HARTREE: f64 = 4.556_335_252_912_0e-6;
/// Sublevels of the triplet reactant.
const TRIPLET: f64 = 3.0;
/// Moves the singlet of the ring closure to the barrier of CASPT2, in hartree.
const CASPT2_SHIFT: f64 = -0.015_692_25;
/// Standard error of a component of an ORCA gradient in hartree per bohr.
const GRADIENT_ERROR: f64 = 1e-5;
/// Standard error of an ORCA energy in hartree. The integration grid does not turn with
/// the molecule.
const ENERGY_ERROR: f64 = 1e-5;
/// Smallest difference between the actions of two paths over `hbar` where each has a rate
/// of its own. The harmonic rates of a path and its image together are too large by up to
/// 17 % there, and by more below.
const SEPARATION: f64 = 0.25;
/// Latest points of a surface that join its fit besides the centre.
const FITTED_POINTS: usize = 48;
/// Smallest change of a coordinate between two of them, in bohr.
const POINT_SPACING: f64 = 0.02;

/// Reactions of triplet diradicals.
#[derive(Debug, Clone, Copy, ValueEnum)]
#[value(rename_all = "snake_case")]
pub enum Reaction {
    /// Ring closure of cyclopentane-1,3-diyl.
    Unshifted,
    /// The same with the singlet at the barrier of CASPT2.
    Caspt2Shifted,
    /// Closure of the cage dione with hydrogen in place of bromine.
    HSubstituted,
    /// Closure of the dibromo cage dione.
    DibromoBr2,
}

/// Files and settings of a reaction.
struct Case {
    /// Start of the names in the cache.
    label: &'static str,
    /// Calculation at the minimum of the triplet.
    minimum: &'static str,
    /// Calculations at the crossing point, without `_T` and `_S`.
    crossing: &'static str,
    /// Added to the energy of the singlet, in hartree.
    singlet_shift: f64,
    temperatures: &'static [f64],
}

impl Reaction {
    fn name(self) -> String {
        self.to_possible_value()
            .map(|value| value.get_name().to_string())
            .unwrap_or_default()
    }

    fn case(self) -> Case {
        let housane = Case {
            label: "housane_unshifted",
            minimum: "cyp_T_opt",
            crossing: "cyp_mecp",
            singlet_shift: 0.0,
            temperatures: &[300.0, 200.0, 150.0, 100.0, 75.0, 50.0],
        };
        let cage = Case {
            label: "cagedione_hsub",
            minimum: "cubane_T_opt",
            crossing: "cubane_mecp",
            singlet_shift: 0.0,
            temperatures: &[300.0, 200.0, 100.0, 50.0],
        };
        match self {
            Self::Unshifted => housane,
            Self::Caspt2Shifted => Case {
                label: "housane_caspt2",
                crossing: "shift_cyp_mecp",
                singlet_shift: CASPT2_SHIFT,
                ..housane
            },
            Self::HSubstituted => cage,
            Self::DibromoBr2 => Case {
                label: "cagedione_br2",
                minimum: "cubane_Br2_T_opt",
                crossing: "cubane_Br2_mecp",
                ..cage
            },
        }
    }
}

fn temperature(text: &str) -> Result<f64, String> {
    text.trim()
        .parse()
        .ok()
        .filter(|value: &f64| value.is_finite() && *value > 0.0)
        .ok_or_else(|| "a temperature is a positive number".into())
}

/// Settings of a temperature ladder.
#[derive(Debug, Args)]
pub struct LadderArgs {
    #[arg(value_enum)]
    reaction: Reaction,
    /// Directory with ORCA results at the minimum or at the crossing point. Can be
    /// given more than once.
    #[arg(long, required = true)]
    anchors: Vec<PathBuf>,
    /// ORCA, or a program that takes its place.
    #[arg(long)]
    orca: PathBuf,
    /// Directory that keeps the results of ORCA by geometry.
    #[arg(long)]
    cache: PathBuf,
    /// Directory of the running calculations.
    #[arg(long)]
    scratch: PathBuf,
    /// Shared library of gpridge.
    #[arg(long)]
    gpridge: PathBuf,
    /// Temperatures in kelvin, those of the reaction by default.
    #[arg(long, value_delimiter = ',', value_parser = temperature)]
    temperatures: Vec<f64>,
    /// Processes of one energy and gradient.
    #[arg(long, default_value_t = 4)]
    gradient_processes: usize,
    /// Energies and gradients at the same time.
    #[arg(long, default_value_t = 1)]
    gradient_runs: usize,
    /// Processes of one Hessian, those of a gradient by default.
    #[arg(long)]
    hessian_processes: Option<usize>,
    /// Hessians at the same time.
    #[arg(long, default_value_t = 1)]
    hessian_runs: usize,
    /// Megabytes of one process (`%maxcore`).
    #[arg(long, default_value_t = 800)]
    memory: usize,
    /// Elements of a panel. Below 120 K there are at least two.
    #[arg(long, default_value_t = 1)]
    elements: usize,
    /// Polynomial degree of an element.
    #[arg(long, default_value_t = 4)]
    degree: usize,
    /// Largest order of the curvature along the path, a power of two.
    #[arg(long, default_value_t = 8)]
    curvature_order: usize,
    /// Accepted change of the logarithm of the rate between two orders.
    #[arg(long, default_value_t = 0.01)]
    curvature_tolerance: f64,
}

type Fit = GpCurvaturePes<OrcaSurface>;

/// Results of one temperature by name.
type Row = Map<String, Value>;

/// A molecule with energies counted from the minimum of its triplet.
struct Molecule {
    reactant: Anchor,
    /// Triplet and singlet at the crossing point.
    crossing: [Anchor; 2],
    /// Triplet and singlet.
    surfaces: [OrcaSurface; 2],
    /// Energy of the crossing point.
    barrier: f64,
    /// Spin-orbit coupling in wavenumbers.
    coupling: f64,
    /// Operations of the crossing point.
    symmetry: Symmetry,
}

/// Where the path of the next temperature starts.
struct Start {
    hop: Vec<f64>,
    /// Time on the triplet over the whole period.
    split: f64,
    turning_points: [Vec<f64>; 2],
    curvature: Option<OrbitCurvature>,
    /// It is a path that has left a symmetry of the crossing point and has a rate.
    has_image: bool,
}

/// What a path at one temperature is solved with.
struct Problem<'a> {
    seed: LobattoGoldenSeed,
    /// The seed comes from a path beside its image, see [`Start::has_image`].
    has_image: bool,
    options: LobattoSurrogateOptions,
    refinement: PathCurvatureOptions,
    symmetry: &'a Symmetry,
}

/// A rate in atomic units.
fn per_second(rate: f64) -> f64 {
    rate / AU_TIME_S
}

fn largest_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0, |gap: f64, (p, q)| gap.max((p - q).abs()))
}

/// Adds the fields of an object to a row.
fn add(row: &mut Row, fields: Value) {
    if let Value::Object(fields) = fields {
        row.extend(fields);
    }
}

/// Hop and turning points of a path, one after the other.
fn landmarks(orbit: &LobattoGoldenOrbit) -> Vec<f64> {
    [
        orbit.hop(),
        orbit.turning_reactant(),
        orbit.turning_product(),
    ]
    .concat()
}

/// A stationary path. Its nodes are listed from the hop to the turning point,
/// first on the triplet and then on the singlet. Their times count from the hop,
/// in atomic units. `distance_from_image_bohr` is the largest one of an atom.
fn path_fields(orbit: &LobattoGoldenOrbit, period: f64, symmetry: &Symmetry) -> Value {
    let [reactant, product] = [0, 1].map(|surface| {
        let nodes = orbit.path(surface).into_iter();
        nodes.unzip::<f64, Vec<f64>, Vec<_>, Vec<_>>()
    });
    let images = symmetry.images(&landmarks(orbit));
    json!({
        "equivalent_paths": images.count,
        "distance_from_image_bohr": images.distance,
        "lobatto_action_hbar": orbit.action(),
        "hop_time_fraction": orbit.tau() / period,
        "residual": orbit.residual(),
        "residual_tolerance": orbit.tolerance(),
        "surrogate_passes": orbit.iterations(),
        "direct_iterations": orbit.direct_iterations(),
        "hop_bohr": orbit.hop(),
        "turning_points_bohr": [orbit.turning_reactant(), orbit.turning_product()],
        "path_times_au": [reactant.0, product.0],
        "path_bohr": [reactant.1, product.1],
    })
}

/// Orders of the interpolated Hessian. The rate is the one of all `paths`.
fn level_fields(levels: &[CurvatureLevel], paths: f64) -> Value {
    levels
        .iter()
        .map(|level| {
            let rate = level
                .log_rate
                .map(|log_rate| per_second(paths * exp_certified(log_rate)));
            json!({
                "order": level.order,
                "hessians": level.hessians,
                "rate_s_inv": rate,
                "gradient_gap": level.gradient_gap,
            })
        })
        .collect()
}

/// The rate of all equivalent `paths` and the terms of one. In atomic units, with the
/// action `S` and the coupling `Delta` in hartree,
/// ```text
/// ln k = ln(2 pi) / 2 + 2 ln Delta - ln(-tau_curvature) / 2 + log_fluctuation
///        - S - log_reactant_partition + ln equivalent_paths.
/// ```
fn rate_fields(rate: &LobattoGoldenRate, paths: f64) -> Value {
    json!({
        "lobatto_rate_s_inv": per_second(paths * rate.rate),
        "tau_curvature": rate.tau_curvature,
        "log_fluctuation": rate.dtn.log_prefactor_ratio,
        "log_reactant_partition": rate.log_partition,
    })
}

/// Difference between the actions of two paths over `hbar`.
struct Gap {
    size: f64,
    error: f64,
}

impl Gap {
    fn between(upper: &LobattoGoldenOrbit, lower: &LobattoGoldenOrbit) -> Self {
        let [a, b] = [upper, lower].map(|orbit| orbit.action_error(ENERGY_ERROR));
        Self {
            size: upper.action() - lower.action(),
            error: hypot_certified(a, b),
        }
    }

    /// The lower path has a rate of its own.
    fn separates(&self) -> bool {
        self.size > SEPARATION.max(3.0 * self.error)
    }

    fn fields(&self) -> Value {
        json!({
            "action_difference_hbar": self.size,
            "action_difference_error_hbar": self.error,
        })
    }
}

impl Problem<'_> {
    /// Path and rate on a pair of surfaces with `hbar = 1`, and the number of equivalent
    /// paths. Each result goes to `row` as soon as it is known, so the row of a path
    /// without a rate has the path.
    ///
    /// The row has the fields of the path with the rate, or of the one that is refused.
    /// `upper_path` is the one from which the path of the row is separate, and
    /// `lower_path` one that is not separate from it.
    fn solve<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        hessians: &mut PathHessians<'_, R, P>,
        row: &mut Row,
    ) -> Result<(PathCurvatureRate, usize), SiError> {
        let period = pair.period;
        let described = |orbit: &LobattoGoldenOrbit| {
            let mut fields = Row::new();
            add(&mut fields, path_fields(orbit, period, self.symmetry));
            fields
        };
        let (seed, options) = (&self.seed, &self.options);
        let orbit = lobatto_golden_rule_surrogate_orbit(pair, seed, options, Some(&mut *hessians))?;
        row.extend(described(&orbit));
        // The gap grows when the temperature falls, so it is found once.
        if !self.has_image && self.symmetry.images(&landmarks(&orbit)).count > 1 {
            let kept = self.symmetric_seed(&orbit);
            let kept =
                lobatto_golden_rule_surrogate_orbit(pair, &kept, options, Some(&mut *hessians))?;
            let gap = Gap::between(&kept, &orbit);
            let mut upper = described(&kept);
            add(&mut upper, gap.fields());
            row.insert("upper_path".into(), upper.into());
            if !gap.separates() {
                return Err(SiError::runtime(
                    "the path is not separate from its image under a symmetry",
                ));
            }
            return self.rate(pair, &orbit, hessians, row);
        }
        let refused = match self.rate(pair, &orbit, hessians, row) {
            Err(error @ SiError::Golden(GoldenRefusal::OrbitIndex { even: 1.., .. })) => error,
            done => return done,
        };
        let order = self.refinement.max_order;
        let left = match lobatto_golden_rule_broken_orbit(pair, &orbit, options, order, hessians) {
            Ok(left) => left,
            Err(error) => {
                let lower = json!({ "reason": error.to_string() });
                row.insert("lower_path".into(), lower);
                return Err(refused);
            }
        };
        let gap = Gap::between(&orbit, &left);
        let mut lower = described(&left);
        if !gap.separates() {
            add(&mut lower, gap.fields());
            row.insert("lower_path".into(), lower.into());
            return Err(refused);
        }
        let mut upper = described(&orbit);
        add(&mut upper, gap.fields());
        add(&mut upper, json!({ "reason": refused.to_string() }));
        row.insert("upper_path".into(), upper.into());
        row.extend(lower);
        self.rate(pair, &left, hessians, row)
    }

    /// Seed of the path that keeps the symmetry, from one that has left it.
    fn symmetric_seed(&self, orbit: &LobattoGoldenOrbit) -> LobattoGoldenSeed {
        let mean = self.symmetry.mean(&landmarks(orbit));
        let mut geometries = mean.chunks_exact(orbit.hop().len()).map(<[f64]>::to_vec);
        LobattoGoldenSeed {
            hop: geometries.next().unwrap_or_default(),
            tau: orbit.tau(),
            turning_reactant: geometries.next(),
            turning_product: geometries.next(),
            ..self.seed.clone()
        }
    }

    /// Rate of a path and its images. The orders of a rate that does not converge stay in
    /// `row`.
    fn rate<R: Pes, P: Pes>(
        &self,
        pair: &mut DiabaticPair<R, P>,
        orbit: &LobattoGoldenOrbit,
        hessians: &mut PathHessians<'_, R, P>,
        row: &mut Row,
    ) -> Result<(PathCurvatureRate, usize), SiError> {
        let (seed, base) = (&self.seed, &self.options.base);
        let count = self.symmetry.images(&landmarks(orbit)).count;
        let paths = count as f64;
        let found =
            lobatto_golden_rule_path_rate(pair, orbit, seed, base, &self.refinement, hessians);
        let levels = match &found {
            Ok(path) => Some(&path.levels),
            Err(SiError::PathCurvature(
                PathCurvatureRefusal::NotConverged { levels, .. }
                | PathCurvatureRefusal::GradientGap { levels, .. },
            )) => Some(levels),
            Err(_) => None,
        };
        if let Some(levels) = levels {
            add(
                row,
                json!({ "curvature_levels": level_fields(levels, paths) }),
            );
        }
        let path = found?;
        add(row, rate_fields(&path.rate, paths));
        Ok((path, count))
    }
}

impl Molecule {
    fn load(args: &LadderArgs, case: &Case) -> Result<Self, BenchError> {
        let program = fs::canonicalize(&args.orca)
            .map_err(|error| format!("{}: {error}", args.orca.display()))?;
        for directory in [&args.scratch, &args.cache] {
            fs::create_dir_all(directory)
                .map_err(|error| format!("{}: {error}", directory.display()))?;
        }
        let gradient = Resources {
            processes: args.gradient_processes,
            memory: args.memory,
            concurrent: args.gradient_runs,
        };
        let orca = Arc::new(Orca {
            program,
            scratch: absolute(&args.scratch)?,
            cache: absolute(&args.cache)?,
            gradient,
            hessian: Resources {
                processes: args.hessian_processes.unwrap_or(args.gradient_processes),
                concurrent: args.hessian_runs,
                ..gradient
            },
        });

        let mut reactant = Anchor::load(&args.anchors, case.minimum)?;
        let state = |spin| Anchor::load(&args.anchors, &format!("{}_{spin}", case.crossing));
        let crossing = [state("T")?, state("S")?];
        let [triplet, singlet] = &crossing;
        if [triplet, singlet]
            .iter()
            .any(|anchor| anchor.elements != reactant.elements)
        {
            return Err("the minimum and the crossing point are different molecules".into());
        }
        if gap_after_translation(&triplet.coordinates, &singlet.coordinates) >= SAME_GEOMETRY {
            return Err("the two states of the crossing point have different geometries".into());
        }
        reactant.align(&triplet.coordinates);

        let shifts = [
            -reactant.point.energy,
            case.singlet_shift - reactant.point.energy,
        ];
        let surface = |spin, multiplicity, shift, anchor| {
            OrcaSurface::new(
                &orca,
                format!("{}_{spin}", case.label),
                multiplicity,
                shift,
                anchor,
            )
        };
        let symmetry =
            Symmetry::of_molecule(&triplet.elements, &triplet.masses, &triplet.coordinates);
        Ok(Self {
            symmetry,
            surfaces: [
                surface("T", 3, shifts[0], triplet),
                surface("S", 1, shifts[1], singlet),
            ],
            barrier: 0.5 * (triplet.point.energy + shifts[0] + singlet.point.energy + shifts[1]),
            coupling: spin_orbit_coupling(&args.anchors, &format!("{}_soc.out", case.crossing))?,
            reactant,
            crossing,
        })
    }

    /// Transition-state theory at the crossing point.
    fn limits(&self, temperature: f64) -> Result<NaTstWcRate, SiError> {
        let [triplet, singlet] = &self.crossing;
        let crossing = CrossingPoint {
            coordinates: &triplet.coordinates,
            energy: self.barrier,
            gradients: [&triplet.point.gradient, &singlet.point.gradient],
            hessians: [&triplet.point.hessian, &singlet.point.hessian],
            coupling: self.coupling * WAVENUMBER_IN_HARTREE,
        };
        let reactant = ReactantWell {
            coordinates: &self.reactant.coordinates,
            energy: 0.0,
            hessian: &self.reactant.point.hessian,
            spin_degeneracy: TRIPLET,
        };
        let beta = 1.0 / (KB_HARTREE * temperature);
        na_tst_and_wc_rate(&crossing, &reactant, &self.reactant.masses, beta, 1.0, true)
    }

    /// A short path through the crossing point. The forces of the two states
    /// balance there when the times on them have this ratio.
    fn start(&self, limits: &NaTstWcRate) -> Start {
        let (triplet, singlet) = limits.slopes_mw;
        let hop = &self.crossing[0].coordinates;
        let force = &self.crossing[1].point.gradient;
        let size = force.iter().map(|g| g * g).sum::<f64>().sqrt();
        Start {
            hop: hop.clone(),
            split: (singlet / (singlet - triplet)).clamp(0.1, 0.9),
            turning_points: [
                hop.iter()
                    .zip(&self.reactant.coordinates)
                    .map(|(x, r)| 0.8 * x + 0.2 * r)
                    .collect(),
                hop.iter()
                    .zip(force)
                    .map(|(x, g)| x - 0.12 * g / size)
                    .collect(),
            ],
            curvature: None,
            has_image: false,
        }
    }

    /// Fit of the triplet (0) or the singlet (1) around its Hessian next to `hop`.
    fn fit(&self, spin: usize, library: &Path, hop: &[f64]) -> Result<Fit, SiError> {
        let surface = &self.surfaces[spin];
        let points = surface.points();
        let (centre, point) = points
            .iter()
            .filter(|(_, point)| !point.hessian.is_empty())
            .min_by(|(a, _), (b, _)| largest_gap(a, hop).total_cmp(&largest_gap(b, hop)))
            .ok_or_else(|| SiError::value("a fit needs a Hessian at one point"))?;
        let variance = GRADIENT_ERROR * GRADIENT_ERROR;
        let mut fit = GpCurvaturePes::new_with_gradient(
            surface.clone(),
            library,
            centre,
            point.energy,
            &point.gradient,
            &point.hessian,
            HillPolicy::Gp,
            |model| {
                model.max_iter = 200;
                model.sigma2 = variance;
                model.jitter_sigma2 = variance;
            },
        )?
        .with_refit_policy(RefitPolicy::Judged { sigmas: 3.0 })?
        .with_distance_expansion()?;
        fit.set_phase(Phase::Orbit);
        fit.learn_points(centre, 1, &[point.energy], &point.gradient);
        if spin == 0 {
            // The path of a low temperature ends near the minimum.
            let minimum = &self.reactant;
            fit.learn_points(&minimum.coordinates, 1, &[0.0], &minimum.point.gradient);
        }
        let mut chosen: Vec<&(Vec<f64>, OrcaPoint)> = Vec::new();
        for known in points.iter().rev() {
            let near = |x: &[f64]| largest_gap(&known.0, x) <= POINT_SPACING;
            if !near(centre) && !chosen.iter().any(|(x, _)| near(x)) {
                chosen.push(known);
            }
        }
        chosen.truncate(FITTED_POINTS);
        for (x, point) in chosen.into_iter().rev() {
            fit.learn_points(x, 1, &[point.energy], &point.gradient);
        }
        Ok(fit)
    }

    /// True Hessians at points of a path.
    fn hessians(&self, points: &[PathPoint]) -> Result<Vec<CurvatureSample>, SiError> {
        let batch: Vec<_> = points
            .iter()
            .map(|point| (&self.surfaces[point.surface], &point.coordinates[..]))
            .collect();
        let found = evaluate(&batch, Task::Hessian)?;
        Ok(found
            .into_iter()
            .map(|point| CurvatureSample {
                gradient: point.gradient,
                hessian: point.hessian,
            })
            .collect())
    }

    fn calls(&self) -> SurfaceCalls {
        let mut calls = self.surfaces[0].calls();
        calls += self.surfaces[1].calls();
        calls
    }

    /// Path and rate at one temperature, and the start of the next one. A
    /// temperature that fails leaves in `row` what was found before.
    fn solve(
        &self,
        args: &LadderArgs,
        temperature: f64,
        start: &Start,
        row: &mut Row,
    ) -> Result<Start, SiError> {
        let limits = self.limits(temperature)?;
        let beta = 1.0 / (KB_HARTREE * temperature);
        let elements = if temperature < 120.0 {
            args.elements.max(2)
        } else {
            args.elements
        };
        add(
            row,
            json!({
                "lobatto_elements": [elements, elements],
                "lobatto_degree": args.degree,
                "na_tst_rate_s_inv": per_second(limits.na_tst_rate),
                "wc_rate_s_inv": per_second(limits.wc_rate),
                "wc_kappa": limits.kappa_wc,
            }),
        );
        // A gradient enters the gradient of the action times the mean duration of
        // an element. The largest of the many components has about three standard
        // errors.
        let noise = 3.0 * GRADIENT_ERROR * beta / (4.0 * elements as f64);
        let options = LobattoSurrogateOptions {
            base: LobattoGoldenOptions {
                elements_reactant: elements,
                elements_product: elements,
                degree: args.degree,
                extra_quad_nodes: 0,
                newton_tolerance: noise.max(1e-3),
                free_cartesian: true,
                spin_degeneracy_reactant: TRIPLET,
                reactant_hessian_override: Some(self.reactant.point.hessian.clone()),
                reactant_check: ReactantCheck::Gradient(self.reactant.point.gradient.clone()),
                min_split: 1e-4,
                ..LobattoGoldenOptions::default()
            },
            max_surrogate_passes: 16,
            max_pass_coord_step: 0.5,
            initial_curvature: start.curvature.clone(),
            ..LobattoSurrogateOptions::default()
        };
        let seed = LobattoGoldenSeed {
            hop: start.hop.clone(),
            tau: start.split * beta,
            reactant: self.reactant.coordinates.clone(),
            reactant_energy_override: Some(0.0),
            turning_reactant: Some(start.turning_points[0].clone()),
            turning_product: Some(start.turning_points[1].clone()),
        };
        let mut pair = DiabaticPair::new(
            self.fit(0, &args.gpridge, &start.hop)?,
            self.fit(1, &args.gpridge, &start.hop)?,
            self.coupling * WAVENUMBER_IN_HARTREE,
            1.0,
            self.reactant.masses.clone(),
            beta,
        )?;
        let problem = Problem {
            seed,
            has_image: start.has_image,
            options,
            refinement: PathCurvatureOptions {
                max_order: args.curvature_order,
                tolerance: args.curvature_tolerance,
                ..PathCurvatureOptions::default()
            },
            symmetry: &self.symmetry,
        };
        let mut hessians =
            |_: &mut DiabaticPair<Fit, Fit>, points: &[PathPoint]| self.hessians(points);
        let before = self.calls();
        let solved = problem.solve(&mut pair, &mut hessians, row);
        let after = self.calls();
        add(
            row,
            json!({
                "orca_energy_grad_evals": after.gradients - before.gradients,
                "orca_hessian_evals": after.hessians - before.hessians,
                "gpridge_surrogate_hessians":
                    pair.reactant.stats.gp_hessians + pair.product.stats.gp_hessians,
            }),
        );
        let (path, count) = solved?;
        let kappa = count as f64 * path.rate.rate / limits.na_tst_rate;
        add(row, json!({ "lobatto_kappa": kappa }));
        let orbit = &path.rate.orbit;
        Ok(Start {
            hop: orbit.hop().to_vec(),
            split: (orbit.tau() / beta).clamp(0.02, 0.98),
            turning_points: [orbit.turning_reactant(), orbit.turning_product()]
                .map(<[f64]>::to_vec),
            curvature: Some(path.curvature),
            has_image: count > 1,
        })
    }
}

/// Solves the ladder of a reaction and writes `b3_<reaction>.json` after every
/// temperature. The ladder goes on after a temperature that fails, and then ends
/// with an error. The record has the results of such a temperature up to the
/// failure and its reason.
pub fn run(args: &LadderArgs, out_dir: &Path) -> Result<(), BenchError> {
    let (name, case) = (args.reaction.name(), args.reaction.case());
    let molecule = Molecule::load(args, &case)?;
    let mut temperatures = args.temperatures.clone();
    if temperatures.is_empty() {
        temperatures = case.temperatures.to_vec();
    }
    temperatures.sort_by(|a, b| b.total_cmp(a));

    // The slopes, the frequencies and the onset hold at every temperature.
    let limits = molecule.limits(temperatures[0])?;
    let mut start = molecule.start(&limits);
    let mut record = json!({
        "reaction": name,
        "method": METHOD,
        "elements": molecule.reactant.elements,
        "n_atoms": molecule.reactant.elements.len(),
        "n_dof": molecule.reactant.coordinates.len(),
        "rigid_modes": molecule.reactant.coordinates.len() - limits.reactant_frequencies.len(),
        "spin_degeneracy_reactant": TRIPLET,
        "soc_cm_inv": molecule.coupling,
        "singlet_shift_kcal_mol": case.singlet_shift * HARTREE_IN_KCAL_MOL,
        "barrier_kcal_mol": molecule.barrier * HARTREE_IN_KCAL_MOL,
        "t_onset_K": limits.kb_t_onset / KB_HARTREE,
        "anchor_hessians": 3,
        "curvature_tolerance": args.curvature_tolerance,
    });
    let file = out_dir.join(format!("b3_{name}.json"));
    let (mut rows, mut failures) = (Vec::new(), Vec::new());
    for temperature in temperatures {
        let mut row = Row::new();
        add(&mut row, json!({ "temperature_K": temperature }));
        match molecule.solve(args, temperature, &start, &mut row) {
            Ok(next) => {
                eprintln!(
                    "{name} at {temperature} K: S/hbar = {}, k = {} s^-1",
                    row["lobatto_action_hbar"], row["lobatto_rate_s_inv"]
                );
                rows.push(row);
                start = next;
            }
            Err(error) => {
                eprintln!("{name} at {temperature} K failed: {error}");
                add(&mut row, json!({ "reason": error.to_string() }));
                failures.push(row);
            }
        }
        record["temperatures"] = json!(rows);
        record["failures"] = json!(failures);
        write_record(&file, &record)?;
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!("{} temperatures of {name} failed", failures.len()).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surfaces::{model_surface, Count, Jet};

    /// Two minima at `(-1, -1)` and `(-1, 1)`.
    fn two_wells(x: &[f64]) -> Jet {
        let (along, across) = (x[0] + 1.0, x[1] * x[1] - 1.0);
        (
            0.5 * along * along + 0.125 * across * across,
            vec![along, 0.5 * across * x[1]],
            vec![1.0, 0.0, 0.0, 1.5 * x[1] * x[1] - 0.5],
        )
    }

    /// One minimum at `(1, 0)`, as high as the saddle between the two wells.
    fn one_well(x: &[f64]) -> Jet {
        let along = x[0] - 1.0;
        (
            0.5 * (along * along + x[1] * x[1]) + 0.125,
            vec![along, x[1]],
            vec![1.0, 0.0, 0.0, 1.0],
        )
    }

    fn between_wells(
        scale: f64,
        beta: f64,
        across: f64,
        row: &mut Row,
    ) -> Result<(PathCurvatureRate, usize), SiError> {
        refined_between_wells(scale, beta, across, PathCurvatureOptions::default(), row)
    }

    /// Path and rate between the wells with `scale` times their masses and energies, at the
    /// inverse temperature `beta`. The passes start at `y = across`.
    fn refined_between_wells(
        scale: f64,
        beta: f64,
        across: f64,
        refinement: PathCurvatureOptions,
        row: &mut Row,
    ) -> Result<(PathCurvatureRate, usize), SiError> {
        let scaled = move |surface: usize, x: &[f64]| -> Jet {
            let (energy, gradient, hessian) = [two_wells, one_well][surface](x);
            let times = |values: Vec<f64>| values.iter().map(|value| scale * value).collect();
            (scale * energy, times(gradient), times(hessian))
        };
        let surface = |which| model_surface(move |x: &[f64]| scaled(which, x), Count::default());
        let mut pair = DiabaticPair::new(surface(0), surface(1), 0.01, 1.0, vec![scale; 2], beta)?;
        let turn =
            |path: &[f64]| -> Vec<f64> { path.chunks(2).flat_map(|r| [r[0], -r[1]]).collect() };
        let problem = Problem {
            seed: LobattoGoldenSeed {
                hop: vec![0.0, across],
                tau: 0.5 * beta,
                reactant: vec![-1.0, 1.0],
                reactant_energy_override: Some(0.0),
                turning_reactant: Some(vec![-0.5, across]),
                turning_product: Some(vec![0.5, across]),
            },
            has_image: false,
            options: LobattoSurrogateOptions {
                base: LobattoGoldenOptions {
                    newton_tolerance: 1e-8 * scale,
                    ..LobattoGoldenOptions::default()
                },
                ..LobattoSurrogateOptions::default()
            },
            refinement,
            symmetry: &Symmetry(vec![Box::new(turn)]),
        };
        let mut hessians = |_: &mut DiabaticPair<_, _>, points: &[PathPoint]| {
            let sample = |point: &PathPoint| {
                let (_, gradient, hessian) = scaled(point.surface, &point.coordinates);
                CurvatureSample { gradient, hessian }
            };
            Ok(points.iter().map(sample).collect())
        };
        problem.solve(&mut pair, &mut hessians, row)
    }

    /// The rate of a row is the sum of its terms.
    fn assert_sum_of_terms(row: &Row) {
        let value = |name: &str| row[name].as_f64().unwrap();
        let sum = 0.5 * std::f64::consts::TAU.ln() + 2.0 * 0.01_f64.ln()
            - 0.5 * (-value("tau_curvature")).ln()
            + value("log_fluctuation")
            - value("lobatto_action_hbar")
            - value("log_reactant_partition")
            + value("equivalent_paths").ln();
        let log_rate = value("lobatto_rate_s_inv").ln() + AU_TIME_S.ln();
        assert!((sum - log_rate).abs() < 1e-11, "{sum} and {log_rate}");
        let last = row["curvature_levels"].as_array().unwrap().last().unwrap();
        assert_eq!(last["rate_s_inv"], row["lobatto_rate_s_inv"]);
    }

    fn assert_close(value: &Value, expected: f64, tolerance: f64) {
        let gap = value.as_f64().map(|value| (value - expected).abs());
        assert!(gap < Some(tolerance), "{value} and {expected}");
    }

    #[test]
    fn a_path_on_the_mirror_line_counts_once() {
        let mut row = Row::new();
        let (_, count) = between_wells(1.0, 2.0, 0.0, &mut row).unwrap();
        assert_eq!((count, &row["equivalent_paths"]), (1, &json!(1)));
        assert_sum_of_terms(&row);
        assert!(!row.contains_key("upper_path") && !row.contains_key("lower_path"));
    }

    #[test]
    fn a_path_without_a_rate_stays_in_its_row() {
        let mut row = Row::new();
        let error = between_wells(1.0, 6.0, 0.0, &mut row).unwrap_err();
        let unstable = "golden_rule_refusal:orbit_index:even=1:odd=0";
        assert!(error.to_string().starts_with(unstable), "{error}");
        assert!(!row.contains_key("lobatto_rate_s_inv"));
        for surface in 0..2 {
            let times = row["path_times_au"][surface].as_array().unwrap();
            let nodes = row["path_bohr"][surface].as_array().unwrap();
            assert!(!nodes.is_empty() && nodes.len() == times.len());
            for node in nodes {
                let across = node[1].as_f64().unwrap();
                assert!(across.abs() < 1e-12, "{across}");
            }
        }
        // The path beside it is too close for a rate.
        let lower = &row["lower_path"];
        assert_eq!(lower["equivalent_paths"], 2);
        assert_close(&lower["lobatto_action_hbar"], 2.553345135, 1e-7);
        assert_close(&lower["action_difference_hbar"], 0.006951372, 1e-7);
    }

    #[test]
    fn a_separate_path_and_its_image_have_a_rate() {
        let (scale, mut row) = (50.0, Row::new());
        let (_, count) = between_wells(scale, 8.0, 0.0, &mut row).unwrap();
        assert_eq!((count, &row["equivalent_paths"]), (2, &json!(2)));
        assert_close(&row["lobatto_action_hbar"], scale * 2.886716099, 1e-4);
        assert_sum_of_terms(&row);
        let upper = &row["upper_path"];
        assert_eq!(upper["equivalent_paths"], 1);
        assert_close(&upper["action_difference_hbar"], scale * 0.041339061, 1e-4);
        let reason = upper["reason"].as_str().unwrap();
        assert!(reason.contains("orbit_index:even=1:odd=0"), "{reason}");
    }

    #[test]
    fn the_orders_of_a_rate_that_does_not_converge_stay_in_its_row() {
        let (mut converged, mut refused) = (Row::new(), Row::new());
        between_wells(50.0, 8.0, 0.0, &mut converged).unwrap();
        let refinement = PathCurvatureOptions {
            tolerance: 1e-15,
            ..PathCurvatureOptions::default()
        };
        let error = refined_between_wells(50.0, 8.0, 0.0, refinement, &mut refused).unwrap_err();
        assert!(matches!(error, SiError::PathCurvature(_)), "{error}");
        assert!(!refused.contains_key("lobatto_rate_s_inv"));
        let levels = |row: &Row| row["curvature_levels"].as_array().unwrap().clone();
        let (accepted, all) = (levels(&converged), levels(&refused));
        let orders: Vec<&Value> = all.iter().map(|level| &level["order"]).collect();
        assert_eq!(orders, [1, 2, 4, 8]);
        assert_eq!(accepted, all[..accepted.len()]);
    }

    /// The passes start beside the mirror line and end on the path off it.
    #[test]
    fn a_path_that_leaves_the_line_on_its_way_is_compared_too() {
        let mut row = Row::new();
        let error = between_wells(1.0, 5.05, 0.095, &mut row).unwrap_err();
        assert!(matches!(error, SiError::Runtime(_)), "{error}");
        assert_eq!(row["equivalent_paths"], 2);
        assert!(!row.contains_key("lobatto_rate_s_inv"));
        let upper = &row["upper_path"];
        assert_eq!(upper["equivalent_paths"], 1);
        let gap = upper["action_difference_hbar"].as_f64().unwrap();
        assert!(gap > 0.0 && gap < 1e-3, "{gap}");
    }

    #[test]
    fn reactions_keep_their_names() {
        let names: Vec<String> = Reaction::value_variants()
            .iter()
            .map(|reaction| reaction.name())
            .collect();
        assert_eq!(
            names,
            [
                "unshifted",
                "caspt2_shifted",
                "h_substituted",
                "dibromo_br2"
            ]
        );
    }

    #[test]
    fn temperatures_are_positive() {
        assert_eq!(temperature(" 300"), Ok(300.0));
        for text in ["0", "-20", "inf", "NaN", "cold"] {
            assert!(temperature(text).is_err(), "{text}");
        }
    }
}
