//! The rate of an inverted crossing between the engines of a molecule.
//!
//! The time of the hop is negative on the product there, and an instanton between real geometries
//! can miss the rate by far where the reactant softens towards the crossing. So the row has the
//! integral over real time, on the surfaces that [`FittedSurfaces`] fits around the minimum.

use faer::linalg::solvers::DenseSolveCore;
use faer::{c64, Mat};
use serde::Serialize;

use super::*;
use crate::golden_workflow::fitted_surfaces::{
    Curvature, Difference, Engine, FittedRate, FittedSurfaces, MOST_MODES,
};
use crate::golden_workflow::diabatic::APPROXIMATE;
use crate::golden_workflow::real_time::Unsure;
use crate::golden_workflow::{refused, TimeIntegralRecord};
use crate::spectral::{present_moments, principal_inertia};
use crate::ward::mass_center;

/// Warning of a row whose molecule comes back to the crossing point after the integral has ended.
const FIRST_PASS: &str =
    "the molecule vibrates in the product and comes back to the crossing point. The rate and its \
     error bar are for the first pass only. The later ones can make the true rate larger or \
     smaller, and by how much is not known here";
/// Smallest noise of a component of a force that is told apart from none, in hartree/bohr.
const LEAST_NOISE: f64 = 1e-9;

/// The fit of the surfaces of an engine that an integral over real time runs on.
#[derive(Clone, Debug, Serialize)]
pub struct SurfaceFitRecord {
    /// Gradients that the fit has besides those for the two Hessians at the minimum, with those of
    /// the rows before.
    pub gradients: usize,
    /// Error of a component of a force that the fit counts with, from its roughness and from its
    /// distance to the slope of the energies of the engine.
    pub force_error_hartree_per_bohr: f64,
    /// Standard deviation of the leading order of `ln k` by what the fit leaves open, on the contour
    /// of the best fit. A change of the next order or of the contour is not in it.
    pub ln_deviation: f64,
    /// Distance of the last gradients from what the fit had predicted, over its expected size.
    pub miss: f64,
    /// Part of `ln_rate_error` that the fit sets: twice the deviation, times the miss where that
    /// is above 1, and 0.002 for the sums over the time.
    pub ln_error: f64,
}

/// The fit with the coordinates that it has.
pub(super) struct FittedMolecule {
    surfaces: FittedSurfaces,
    /// Row-major displacements of the coordinates, one column for the zero-point width of each
    /// vibration.
    widths: Vec<f64>,
}

/// Half of the largest distance between two atoms.
fn half_length(x: &[f64]) -> f64 {
    let distance = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
    let atoms = || x.chunks_exact(3);
    let squares = atoms().flat_map(|a| atoms().map(move |b| distance(a, b)));
    0.5 * squares.fold(0.0_f64, |most, own: f64| most.max(own)).sqrt()
}

/// The engines at displacements from the minimum of the reactant.
struct Displaced<'a> {
    engines: &'a Engines,
    minimum: &'a [f64],
    widths: &'a [f64],
}

fn displaced(minimum: &[f64], widths: &[f64], along: &[f64]) -> Vec<f64> {
    let rows = widths.chunks_exact(along.len());
    minimum
        .iter()
        .zip(rows)
        .map(|(x, row)| x + exact_dot_f64(row, along))
        .collect()
}

/// `a^T widths` for each column of the widths.
fn in_widths(a: &[f64], widths: &[f64]) -> Vec<f64> {
    let mut found = vec![0.0; widths.len() / a.len()];
    for (value, row) in a.iter().zip(widths.chunks_exact(found.len())) {
        found
            .iter_mut()
            .zip(row)
            .for_each(|(sum, width)| *sum += value * width);
    }
    found
}

impl Engine for Displaced<'_> {
    fn at(&mut self, state: usize, along: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let x = displaced(self.minimum, self.widths, along);
        let (energy, gradient) = self.engines.states[state].borrow_mut().one(&x)?;
        Ok((
            energy - self.engines.zero,
            in_widths(&gradient, self.widths),
        ))
    }
}

/// Watson's reciprocal inertia of a molecule at displacements from its minimum.
///
/// A rotation with the angular momentum `J` adds `J mu J / 2` to both surfaces. With `I` for the
/// inertia at the minimum, `mu` is `I''^-1 I I''^-1`, where `I''` is linear in the displacements. So
/// it has a value at complex ones too, and in first order the rotation of a rate has the mean of `mu`
/// over the paths. A linear molecule turns about two axes.
struct Reciprocal {
    /// The rows of all atoms in the coordinates of the principal axes, times the root of the mass: the
    /// place at the minimum, and the change by each vibration.
    atoms: Vec<[(f64, Vec<f64>); 3]>,
    /// The axes with a rotation, and the roots of the moments there.
    axes: Vec<(usize, f64)>,
}

impl Reciprocal {
    fn new(minimum: &[f64], widths: &[f64], masses: &[f64]) -> Result<Self, SiError> {
        let linear = molecule_is_linear(minimum, masses)?;
        let inertia = principal_inertia(minimum, masses)?;
        let centre = mass_center(minimum, masses)?;
        let modes = widths.len() / masses.len();
        let atoms = 0..masses.len() / 3;
        let atoms = atoms.map(|atom| {
            let root = masses[3 * atom].sqrt();
            [0, 1, 2].map(|axis| {
                let axis = &inertia.axes[axis];
                let along = |of: &dyn Fn(usize) -> f64| -> f64 {
                    root * (0..3).map(|c| axis[c] * of(c)).sum::<f64>()
                };
                let moved = (0..modes).map(|k| along(&|c| widths[(3 * atom + c) * modes + k]));
                (
                    along(&|c| minimum[3 * atom + c] - centre[c]),
                    moved.collect(),
                )
            })
        });
        let kept = present_moments(&inertia, linear).into_iter();
        Ok(Self {
            atoms: atoms.collect(),
            axes: kept.map(|k| (k, inertia.moments[k].sqrt())).collect(),
        })
    }

    /// `mu` times the roots of the moments of the minimum on both sides, where it is the unit matrix.
    fn at(&self, along: &[c64]) -> Vec<c64> {
        let n = self.axes.len();
        let mut inertia = Mat::<c64>::zeros(n, n);
        for atom in &self.atoms {
            let place = atom.each_ref().map(|(rest, moved)| {
                let moved = moved.iter().zip(along).map(|(width, x)| *x * *width);
                moved.sum::<c64>() + *rest
            });
            let both: c64 = place
                .iter()
                .zip(atom)
                .map(|(x, (rest, _))| *x * *rest)
                .sum();
            for (i, (row, root)) in self.axes.iter().enumerate() {
                inertia[(i, i)] += both / root.powi(2);
                for (j, (column, other)) in self.axes.iter().enumerate() {
                    inertia[(i, j)] -= place[*row] * (atom[*column].0 / (root * other));
                }
            }
        }
        let inverse = inertia.partial_piv_lu().inverse();
        let square = &inverse * &inverse;
        (0..n * n).map(|k| square[(k / n, k % n)]).collect()
    }

    /// Logarithm of the partition function of the rotation over that at the minimum for a mean of
    /// [`Self::at`]. `None` for a mean that is not positive.
    fn log_partition(&self, mean: &[f64]) -> Result<Option<f64>, SiError> {
        let n = self.axes.len();
        if !mean.iter().all(|entry| entry.is_finite()) {
            return Ok(None);
        }
        let symmetric: Vec<f64> = (0..n * n)
            .map(|k| 0.5 * (mean[k] + mean[k % n * n + k / n]))
            .collect();
        let parts = linalg::eigvalsh_values(&symmetric, n)?;
        let logs = parts.iter().map(|part| ln_certified(*part));
        Ok((parts.iter().all(|part| *part > 0.0)).then(|| -0.5 * logs.sum::<f64>()))
    }
}

impl Engines {
    /// Roughness of a component of a force. A force that is smooth and wrong has none.
    fn force_noise(&self) -> f64 {
        let Ok(Some(noise)) = &self.noise else {
            return GRADIENT_ERROR;
        };
        noise.of_a_force().max(LEAST_NOISE)
    }
}

impl FittedMolecule {
    fn new(molecule: &Molecule, engines: &Engines, masses: &[f64]) -> Result<Self, SiError> {
        let State {
            gradient, hessian, ..
        } = &molecule.reactant;
        let split = RigidSplit::new(&molecule.minimum, masses, true)?;
        let n = masses.len() - split.modes;
        let weighted = row_major(&split.reduce(&mass_weighted(hessian, masses)?));
        let (curvatures, vectors) = linalg::eigh(&weighted, n)?;
        if !curvatures.iter().all(|curvature| *curvature > 0.0) {
            return Err(SiError::value("the reactant is not at a minimum"));
        }
        let frequencies: Vec<f64> = curvatures.iter().map(|value| value.sqrt()).collect();
        let mut widths = vec![0.0; masses.len() * n];
        for (row, (own, mass)) in widths.chunks_exact_mut(n).zip(masses).enumerate() {
            for (mode, width) in own.iter_mut().enumerate() {
                let along = (0..n).map(|k| split.internal[[row, k]] * vectors[k * n + mode]);
                *width = along.sum::<f64>() / (2.0 * frequencies[mode] * mass).sqrt();
            }
        }
        let column =
            |mode: usize| -> Vec<f64> { widths.iter().skip(mode).step_by(n).copied().collect() };
        let lengths = (0..n).map(|mode| blue_norm2(&column(mode))).collect();
        let noise = engines.force_noise();
        let columns = (0..n).map(|mode| {
            let rows = hessian.chunks_exact(masses.len());
            let along = column(mode);
            let product: Vec<f64> = rows.map(|row| exact_dot_f64(row, &along)).collect();
            in_widths(&product, &widths)
        });
        let differences = widths
            .chunks_exact(n)
            .zip(masses)
            .map(|(row, mass)| Difference {
                by: (row.iter().zip(&frequencies))
                    .map(|(width, w)| 2.0 * w * mass * width * FOUR_CALL_STEP_BOHR)
                    .collect(),
                weights: row.iter().map(|w| w / FOUR_CALL_STEP_BOHR).collect(),
            });
        let differences = differences.collect();
        let curvature = Curvature {
            hessian: columns.collect::<Vec<_>>().concat(),
            step: FOUR_CALL_STEP_BOHR,
            // A step of one atom turns the molecule too, which the fit does not know.
            share: 0.5 * (FOUR_CALL_STEP_BOHR / half_length(&molecule.minimum)).powi(2),
            differences,
        };
        let away = molecule.crossing.iter().zip(&molecule.minimum);
        let away = away.zip(masses).map(|((x, from), mass)| (x - from) * mass);
        let away = in_widths(&away.collect::<Vec<f64>>(), &widths);
        let towards: Vec<f64> = away
            .iter()
            .zip(&frequencies)
            .map(|(x, w)| 2.0 * w * x)
            .collect();
        let mut surfaces = FittedSurfaces::new(frequencies, lengths, noise, &towards);
        let mut displaced = Displaced {
            engines,
            minimum: &molecule.minimum,
            widths: &widths,
        };
        let reactant = (0.0, in_widths(gradient, &widths), curvature);
        surfaces.start(&mut displaced, reactant)?;
        Ok(Self { surfaces, widths })
    }
}

/// What the row of an inverted crossing has in place of the instanton.
pub(super) struct InvertedRate {
    pub log: f64,
    pub error: Option<f64>,
    /// Why the rate is approximate, besides its error.
    pub doubt: Option<String>,
    /// Whether the molecule comes back, so that the error is that of the first pass only.
    pub comes_back: bool,
    /// Return of the correlation function.
    pub returned: Option<f64>,
    pub record: TimeIntegralRecord,
}

impl InvertedRate {
    /// The rate of a molecule that comes back when the product is `held`. The integral has the first
    /// pass and so has its error, and a warning says that the later ones are missing.
    pub(super) fn with_return(mut self, held: Option<Held>) -> Self {
        if let Some(held) = held {
            self.comes_back = true;
            self.doubt = joined([FIRST_PASS.to_string()].into_iter().chain(self.doubt));
            self.returned = held.returned;
        }
        self
    }

    /// The rate of a molecule close to a line. The next order of the integral has a part of the
    /// change by the bends, and which one is not known, so all of it is in the error.
    pub(super) fn with_bends(mut self, near_line: NearLine) -> Self {
        let open = near_line.ln_factor().abs() + near_line.ln_error();
        self.error = self.error.map(|error| error + open);
        if open > ln_certified(DOUBTFUL_FACTOR) {
            let bends = format!(
                "the reactant or the crossing point is almost straight. The integral over real \
                 time has their bends to the next order in hbar only, and can be wrong by a factor \
                 of {:.1} for them",
                exp_certified(open)
            );
            self.doubt = joined(self.doubt.into_iter().chain([bends]));
        }
        self
    }
}

impl Molecule {
    /// Whether the rate comes from an integral over real time: every crossing is inverted and the
    /// only one of its kind, and the surfaces are engines with a constant coupling and few enough
    /// vibrations. The surfaces are fitted to the vibrations of the minimum, which are not those of
    /// the crossing point when only one of the two is linear. A product that bends down at the
    /// crossing point and is held further out has its rate from the instanton, see
    /// [`Channel::is_held_beyond_a_bend`].
    pub(super) fn has_time_integral(&self, channels: &[Channel<'_>], cost: &mut Cost) -> bool {
        let engines = self.engines.as_ref();
        let inverted = |channel: &Channel<'_>| {
            channel.kind.count == 1
                && channel.log_extra_turn() == 0.0
                && start_share(channel.normal().1) > 1.0
        };
        engines.is_some_and(|engines| engines.coupling.is_none())
            && self.modes() <= MOST_MODES
            && channels.len() == 1
            && channels.iter().all(inverted)
            && !(channels.iter()).any(|channel| channel.is_held_beyond_a_bend(cost))
    }

    /// The integral over real time on fitted surfaces. `None` where it is not the way to the rate,
    /// where no contour lets the correlation function decay, as for a product that is bound, or where
    /// the bends close to a line leave no rate.
    pub(super) fn inverted_rate(
        &self,
        channels: &[Channel<'_>],
        beta: f64,
        coupling: f64,
        cost: &mut Cost,
    ) -> Option<Result<InvertedRate, Unsure>> {
        let engines = self.engines.as_ref()?;
        if !self.has_time_integral(channels, cost) {
            return None;
        }
        let near_line = channels[0].near_line(beta, false).ok()?;
        let found = self.fitted_rate(engines, beta, coupling).transpose()?;
        Some(found.and_then(|found| Ok(self.with_wide_bend(found.with_bends(near_line), beta)?)))
    }

    /// With no error where a straight reactant has a bend that is too wide for the harmonic
    /// vibration. The integral over real time has the bends of the crossing on its contour, also
    /// where the lowest crossing falls along them.
    fn with_wide_bend(&self, found: InvertedRate, beta: f64) -> Result<InvertedRate, SiError> {
        let bends = NearLine::default().with_bends([self.reactant_bend(beta)?, None]);
        bends.require_bends(&self.elements)?;
        if !bends.has_wide_bend() {
            return Ok(found);
        }
        let warning = bends.warning(&self.elements);
        Ok(InvertedRate {
            error: None,
            doubt: joined(found.doubt.into_iter().chain([warning])),
            ..found
        })
    }

    fn fitted_rate(
        &self,
        engines: &Engines,
        beta: f64,
        coupling: f64,
    ) -> Result<Option<InvertedRate>, Unsure> {
        let masses = coordinate_masses(&self.masses_amu);
        let mut known = engines.fit.borrow_mut();
        let fit = match &mut *known {
            Some(fit) => fit,
            empty => empty.insert(FittedMolecule::new(self, engines, &masses)?),
        };
        let mut displaced_engines = Displaced {
            engines,
            minimum: &self.minimum,
            widths: &fit.widths,
        };
        // The rate is the share of one well in what goes through the crossing point.
        let per_second = ln_certified(AU_TIME_S * self.crossings.wells as f64);
        let found = fit.surfaces.rate(&mut displaced_engines, beta, coupling);
        let Some(found) = found.map_err(|unsure| unsure.less(per_second))? else {
            return Ok(None);
        };
        let hop = displaced(&self.minimum, &fit.widths, &found.hop);
        let at_hop = self.turned(&hop, &masses)?;
        // The paths without a mean inertia keep the geometry of the hop, and all of its factor is open.
        let turning = Reciprocal::new(&self.minimum, &fit.widths, &masses)?;
        let along = turning.log_partition(&found.mean(|x| turning.at(x)))?;
        let (turned, left) = match along {
            Some(along) => (along, (along - at_hop).abs()),
            None => (at_hop, at_hop.abs()),
        };
        let FittedRate {
            integral,
            spread,
            miss,
            log_partition,
            contour_is_lost,
            ..
        } = &found;
        // An instanton on the engines would take many thousand calls, so none checks the rate.
        let taken = integral.next_to(None);
        // The errors of the fit have the noise of the energies too, also that of the minimum.
        let more = found.fit_error() + left + self.minimum_error(beta)? + self.wells_error(beta);
        let unit = log_partition + per_second - turned;
        let record = TimeIntegralRecord {
            hop_bohr: Some(hop),
            surface_fit: Some(SurfaceFitRecord {
                gradients: fit.surfaces.geometries(),
                force_error_hartree_per_bohr: fit.surfaces.noise(),
                ln_deviation: *spread,
                miss: *miss,
                ln_error: found.fit_error(),
            }),
            ..TimeIntegralRecord::new(&Ok(integral.clone()), Some(unit), beta)
        };
        Ok(Some(InvertedRate {
            log: taken.log - unit,
            error: taken.error.map(|error| error + more),
            doubt: joined(
                [
                    integral.large.map(|_| {
                        "the next order in hbar is as large as the integral over real time, and no \
                         instanton checks it"
                    }),
                    contour_is_lost.then_some(
                        "many surfaces that fit the engines as well have no such integral",
                    ),
                ]
                .into_iter()
                .flatten()
                .map(str::to_string),
            ),
            comes_back: false,
            returned: None,
            record,
        }))
    }

    /// The best contour of an integral that says nothing about its error, for a row without an
    /// instanton. It has no mean geometry of the hop, so the change of the rotation up to the
    /// crossing point is part of the error.
    pub(super) fn best_contour(&self, unsure: &Unsure, beta: f64) -> Option<InvertedRate> {
        let best = unsure.best()?;
        let masses = coordinate_masses(&self.masses_amu);
        let left = (self.minimum_error(beta).ok())
            .zip(self.turned(&self.crossing, &masses).ok())
            .map(|(left, turned)| {
                left + turned.abs()
                    + self.wells_error(beta)
                    + noise_bar(&[beta * self.energy_noise()[0]])
            });
        let found = InvertedRate {
            log: best.log,
            error: best.error.zip(left).map(|(error, left)| error + left),
            doubt: Some(format!(
                "the rate is that of the integral over real time, because there is no instanton: {}",
                unsure.reason
            )),
            comes_back: false,
            returned: None,
            record: TimeIntegralRecord::new(&Err(unsure.clone()), None, beta),
        };
        self.with_wide_bend(found, beta).ok()
    }

    /// The exact rate of two atoms and its error where there is no instanton and the integral is in
    /// doubt.
    pub(super) fn without_an_instanton(
        &self,
        unsure: &Unsure,
        [log, error]: [f64; 2],
        beta: f64,
    ) -> InvertedRate {
        InvertedRate {
            log: log - ln_certified(AU_TIME_S),
            error: self.minimum_error(beta).ok().map(|left| error + left),
            doubt: Some(format!(
                "the rate is the exact one of the engines along the bond, because there is no \
                 instanton and the integral over real time is not certain: {}",
                unsure.reason
            )),
            comes_back: false,
            returned: None,
            record: TimeIntegralRecord::new(&Err(unsure.clone()), None, beta),
        }
    }

    /// The row of a rate by [`Self::inverted_rate`].
    pub(super) fn inverted_row(
        &self,
        found: InvertedRate,
        classical_rate: Result<f64, SiError>,
        started: Instant,
        temperature: f64,
        calls_before: Option<u64>,
    ) -> GoldenRecord {
        let calls = self.engine_calls_since(calls_before);
        let rate = exp_certified(found.log);
        let error = found.error.filter(|error| error.is_finite());
        let wide = match error {
            None => Some("the rate is approximate: its error is not known".to_string()),
            Some(error) => (error > ln_certified(APPROXIMATE)).then(|| {
                let factor = exp_certified(error);
                format!("the rate is approximate: its error bar is a factor of {factor:.1}")
            }),
        };
        let target_met = wide.is_none() && !found.comes_back;
        // The integral over real time has no factor for the bends of a geometry near a line.
        let almost_linear = self.almost_linear(&Ok(Vec::new()));
        let beta = 1.0 / (KB_HARTREE * temperature);
        let is_open = self.sharing_error(beta) > ln_certified(DOUBTFUL_FACTOR);
        let wells = is_open.then(|| self.wells_warning(beta));
        let light = self.bent_and_light();
        let stiff = self.has_stiff_bends().then(|| STIFF_BENDS.to_string());
        let is_doubtful = [&found.doubt, &wide, &wells, &light, &stiff]
            .iter()
            .any(|reason| reason.is_some());
        let is_doubtful = is_doubtful || self.wells_may_meet(beta);
        let warnings = [
            found.doubt,
            wide,
            wells,
            self.meeting_warning(beta),
            self.minimum_warning(beta),
            light,
            stiff,
            almost_linear,
        ];
        let warning = joined(warnings.into_iter().flatten());
        GoldenRecord {
            temperature_k: temperature,
            status: if is_doubtful { "approximate" } else { "ok" },
            integral_over_leading: None,
            correlation_return: found.returned,
            harmonic_ratio_to_exact: None,
            ratio_to_classical: classical_rate.as_ref().ok().map(|other| rate / other),
            exact_ratio_to_classical: None,
            rate_per_s: Some(rate),
            exact_rate_per_s: None,
            classical_rate_per_s: classical_rate.as_ref().ok().copied(),
            ln_rate: Some(found.log),
            ln_rate_error: error,
            target_met: Some(target_met),
            noise_bar: None,
            action: None,
            product_time_fraction: None,
            newton_steps: None,
            gradients: calls.map(|calls| calls as usize),
            hessians: None,
            engine_calls: calls,
            warning,
            refusal: None,
            exact_refusal: Some(no_exact_result().refusal()),
            classical_refusal: classical_rate.as_ref().err().map(refused),
            channels: None,
            paths: None,
            time_integral: Some(found.record),
            level_mean: None,
            ln_rate_range: None,
            straight_levels: None,
            linear_bonds: None,
            reach: None,
            state_sum: None,
            level_average: None,
            wall_seconds: started.elapsed().as_secs_f64(),
        }
        .with_a_number()
    }

    /// Logarithm of the partition function of the rotation at the hop over that at the minimum.
    pub(super) fn turned(&self, hop: &[f64], masses: &[f64]) -> Result<f64, SiError> {
        let [hop, minimum] = [hop, &self.minimum[..]].map(|x| RigidSplit::new(x, masses, true));
        let (hop, minimum) = (hop?, minimum?);
        Ok(match hop.modes == minimum.modes {
            true => 0.5 * (hop.log_det - minimum.log_det),
            false => 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A molecule whose only coordinate makes it larger has the inertia of its size, and the mean over
    /// two complex geometries is a number for that of their real parts.
    #[test]
    fn a_molecule_that_grows_turns_slower() {
        let masses = coordinate_masses(&[15.994_915, 1.007_825, 1.007_825]);
        let bent = [0.0, 0.3, 0.1, 1.4, 0.3, 1.2, -1.5, 0.3, 1.0];
        let straight = [0.0, 0.0, 0.1, 0.0, 0.0, 1.9, 0.0, 0.0, -2.2];
        for (minimum, axes) in [(bent, 3.0), (straight, 2.0)] {
            let centre = mass_center(&minimum, &masses).unwrap();
            let widths: Vec<f64> = (0..9).map(|k| minimum[k] - centre[k % 3]).collect();
            let turning = Reciprocal::new(&minimum, &widths, &masses).unwrap();
            let of = |x: [c64; 2]| {
                let both = x.map(|x| turning.at(&[x]));
                let mean: Vec<f64> = both[0]
                    .iter()
                    .zip(&both[1])
                    .map(|(a, b)| 0.5 * (a + b).re)
                    .collect();
                turning.log_partition(&mean).unwrap()
            };
            let real = of([c64::new(0.2, 0.0); 2]).unwrap();
            assert!((real - axes * 1.2_f64.ln()).abs() < 1e-12, "{real}");
            let complex = of([c64::new(0.2, 0.3), c64::new(0.2, -0.3)]).unwrap();
            let square = (c64::new(1.2, 0.3) * c64::new(1.2, 0.3)).inv().re;
            assert!(
                (complex + 0.5 * axes * square.ln()).abs() < 1e-12,
                "{complex}"
            );
            // The mean of the squares has no sign that a rotation can have.
            assert_eq!(of([c64::new(-1.0, 0.3), c64::new(-1.0, -0.3)]), None);
        }
    }
}
