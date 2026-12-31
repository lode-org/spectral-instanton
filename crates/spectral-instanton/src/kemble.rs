//! Kemble thermal transmission with a second-order anharmonic barrier action.
//!
//! `kappa` is the Boltzmann average of `P(E) = 1/(1+exp(2 theta(E)))`.
//! `theta` is the one-dimensional barrier action from vibrational perturbation
//! theory at second order, continued to an imaginary barrier frequency.
//! The thermal integral is enclosed by a composite two-point Gauss-Legendre
//! rule and a Bernstein ellipse remainder.

use std::fmt;

use std::ops::{Add, Div, Mul, Neg, Sub};

use maryada::{EnclosureOps, Interval, IntervalOps};
use ndarray::ArrayView1;
use rgsaddle::{index_at, IndexCheck};

use crate::error::SiError;
use crate::linalg;
use crate::pes::{DirectionalProduct, Pes};
use crate::surface::PesPoint;

const WIDTH_LIMIT: f64 = 1.0e-6;
const TAIL_NATS: f64 = 48.0;
const RELATIVE_BUDGET: f64 = 4.0e-7;
const MAX_PANELS: u32 = 20_000;
const MAX_DEPTH: u32 = 36;
const MAX_SLIVER_PANELS: u32 = 4_096;
const MAX_SLIVER_DEPTH: u32 = 36;
const NEGATIVE_CUTOFF: f64 = -1.0e-4;

/// Why a Kemble rate was refused.
#[derive(Clone, Copy, Debug)]
pub enum KembleRefusal {
    /// Temperature must be finite and positive.
    Temperature { value: f64 },
    /// Boltzmann constant must be finite and positive.
    Boltzmann { value: f64 },
    /// Reduced Planck constant must be finite and positive.
    Hbar { value: f64 },
    /// Each mass must be a positive normal float.
    Mass { index: usize, value: f64 },
    /// Each coordinate must be finite.
    Coordinate { index: usize, value: f64 },
    /// Coordinate and mass vectors had different lengths, or the point was empty.
    Dimension { coordinates: usize, masses: usize },
    /// Barrier height `V_ts - E_low` must be strictly positive.
    Barrier { height: f64 },
    /// Reactant energy sat strictly above the barrier top.
    ReactantAbove { energy: f64, barrier: f64 },
    /// The action radicand was negative at this energy.
    Radicand { energy: f64 },
    /// The imaginary barrier frequency must be strictly positive.
    Omega { value: f64 },
    /// The proved enclosure of `ln kappa` was wider than `1e-6`.
    Enclosure { width: f64 },
    /// The radicand sliver hit its panel cap before the bound met the budget.
    /// `bound` is a proved upper bound on the sliver integral.
    Sliver { bound: f64 },
    /// The quadrature spent its panel budget before the tolerance was met.
    Panels,
    /// A computed quantity must be a finite real.
    NonFinite { what: &'static str },
}

impl fmt::Display for KembleRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Temperature { value } => write!(f, "kemble_refusal:temperature:{value}"),
            Self::Boltzmann { value } => write!(f, "kemble_refusal:boltzmann:{value}"),
            Self::Hbar { value } => write!(f, "kemble_refusal:hbar:{value}"),
            Self::Mass { index, value } => {
                write!(f, "kemble_refusal:mass:index={index}:value={value}")
            }
            Self::Coordinate { index, value } => {
                write!(f, "kemble_refusal:coordinate:index={index}:value={value}")
            }
            Self::Dimension {
                coordinates,
                masses,
            } => write!(f, "kemble_refusal:dimension:{coordinates}:{masses}"),
            Self::Barrier { height } => write!(f, "kemble_refusal:barrier:{height}"),
            Self::ReactantAbove { energy, barrier } => {
                write!(
                    f,
                    "kemble_refusal:reactant_above:energy={energy}:barrier={barrier}"
                )
            }
            Self::Radicand { energy } => write!(f, "kemble_refusal:radicand:{energy}"),
            Self::Omega { value } => write!(f, "kemble_refusal:omega:{value}"),
            Self::Enclosure { width } => write!(f, "kemble_refusal:enclosure:{width}"),
            Self::Sliver { bound } => write!(f, "kemble_refusal:sliver:{bound}"),
            Self::Panels => f.write_str("kemble_refusal:panels"),
            Self::NonFinite { what } => write!(f, "kemble_refusal:non_finite:{what}"),
        }
    }
}

impl From<KembleRefusal> for SiError {
    fn from(refusal: KembleRefusal) -> Self {
        SiError::value(refusal.to_string())
    }
}

/// Point at which the thermal rate is requested.
#[derive(Clone, Copy, Debug)]
pub struct KembleQuery<'a> {
    /// Cartesian saddle coordinate.
    pub coordinate: &'a [f64],
    /// Positive masses, one per coordinate.
    pub masses: &'a [f64],
    /// Temperature in the same units as `boltzmann`.
    pub temperature: f64,
    /// Boltzmann constant.
    pub boltzmann: f64,
    /// Reduced Planck constant.
    pub hbar: f64,
    /// Reactant energy on the same zero as the potential.
    pub reactant_energy: f64,
}

/// Barrier data for the thermal integral when the curvature is already known.
#[derive(Clone, Copy, Debug)]
pub struct KembleCurvature {
    /// Barrier top `V_ts`.
    pub barrier: f64,
    /// Nonnegative half-width of the barrier-top enclosure.
    pub barrier_radius: f64,
    /// Imaginary barrier frequency `Omega`.
    pub omega: f64,
    /// Nonnegative half-width of the frequency enclosure.
    pub omega_radius: f64,
    /// Second-order anharmonic constant `x_FF`.
    pub x_ff: f64,
    /// Nonnegative half-width of the `x_FF` enclosure.
    pub x_ff_radius: f64,
    /// Reduced Planck constant.
    pub hbar: f64,
    /// Inverse temperature.
    pub beta: f64,
    /// Reactant energy.
    pub reactant_energy: f64,
}

/// Enclosed `ln kappa`.
#[derive(Clone, Copy, Debug)]
pub struct KembleRate {
    /// A point of the enclosure.
    pub ln_kappa: f64,
    /// Lower endpoint.
    pub lo: f64,
    /// Upper endpoint.
    pub hi: f64,
    /// `hi - lo` rounded up.
    pub bar: f64,
}

#[derive(Clone, Copy, Debug)]
struct Model {
    barrier: Interval,
    omega: Interval,
    x_ff: Interval,
    hbar: Interval,
    beta: Interval,
}

#[derive(Clone, Copy, Debug)]
struct Nominal {
    barrier: f64,
    omega: f64,
    x_ff: f64,
    hbar: f64,
    beta: f64,
}

#[derive(Clone, Copy, Debug)]
enum Rad {
    Negative,
    Straddle,
    Certified,
}

/// Rectangle in the complex plane. Every elementary step is a maryada
/// `Interval` operation, with the same formulas as `ComplexBox`.
#[derive(Clone, Copy, Debug)]
struct Rect {
    re: Interval,
    im: Interval,
}

impl From<Interval> for Rect {
    fn from(re: Interval) -> Self {
        Self {
            re,
            im: Interval::from(0.0),
        }
    }
}

impl From<f64> for Rect {
    fn from(re: f64) -> Self {
        Self::from(Interval::from(re))
    }
}

impl Rect {
    fn new(re: Interval, im: Interval) -> Self {
        Self { re, im }
    }

    fn is_bounded(self) -> bool {
        self.re.is_bounded() && self.im.is_bounded()
    }

    fn recip(self) -> Self {
        let denominator = self.re.sqr() + self.im.sqr();
        Self::new(self.re / denominator, -self.im / denominator)
    }

    fn divide(self, rhs: Self) -> Self {
        self.mul(rhs.recip())
    }

    fn abs(self) -> Interval {
        rgsafemath_core::hypot_certified(self.re, self.im)
    }

    fn arg(self) -> Interval {
        rgsafemath_core::atan2_certified(self.im, self.re)
    }

    fn log(self) -> Self {
        Self::new(self.abs().log(), self.arg())
    }

    fn exp(self) -> Self {
        let magnitude = rgsafemath_core::exp_certified(self.re);
        Self::new(
            magnitude * rgsafemath_core::cos_certified(self.im),
            magnitude * rgsafemath_core::sin_certified(self.im),
        )
    }

    fn sqrt(self) -> Self {
        (self.log() * 0.5).exp()
    }

    fn mag(self) -> f64 {
        self.abs().sup()
    }
}

impl Neg for Rect {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.re, -self.im)
    }
}

impl Add for Rect {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Rect {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for Rect {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Div for Rect {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        self.divide(rhs)
    }
}

impl Add<f64> for Rect {
    type Output = Self;

    fn add(self, rhs: f64) -> Self::Output {
        self + Self::from(rhs)
    }
}

impl Sub<f64> for Rect {
    type Output = Self;

    fn sub(self, rhs: f64) -> Self::Output {
        self - Self::from(rhs)
    }
}

impl Mul<f64> for Rect {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self::Output {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

/// Thermal `ln kappa` from a first-order saddle of `pes`.
pub fn kemble_ln_kappa<P: Pes + Send>(
    pes: P,
    query: KembleQuery<'_>,
) -> Result<KembleRate, SiError> {
    let model = model_from_surface(pes, &query)?;
    enclose_rate(&model, query.reactant_energy)
}

/// Thermal `ln kappa` from an enclosed barrier curvature.
pub fn kemble_barrier_ln_kappa(curvature: KembleCurvature) -> Result<KembleRate, SiError> {
    let model = model_from_curvature(&curvature)?;
    check_height(model.barrier, curvature.barrier, curvature.reactant_energy)?;
    enclose_rate(&model, curvature.reactant_energy)
}

fn model_from_curvature(curvature: &KembleCurvature) -> Result<Model, SiError> {
    if !curvature.hbar.is_finite() || !greater(curvature.hbar, 0.0) {
        return Err(KembleRefusal::Hbar {
            value: curvature.hbar,
        }
        .into());
    }
    if !curvature.beta.is_finite() || !greater(curvature.beta, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "beta" }.into());
    }
    if !curvature.reactant_energy.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "reactant" }.into());
    }
    let omega = widen(curvature.omega, curvature.omega_radius)?;
    if !greater(omega.inf(), 0.0) {
        return Err(KembleRefusal::Omega {
            value: curvature.omega,
        }
        .into());
    }
    let barrier = widen(curvature.barrier, curvature.barrier_radius)?;
    let x_ff = widen(curvature.x_ff, curvature.x_ff_radius)?;
    Ok(Model {
        barrier,
        omega,
        x_ff,
        hbar: Interval::from(curvature.hbar),
        beta: Interval::from(curvature.beta),
    })
}

fn model_from_surface<P: Pes + Send>(pes: P, query: &KembleQuery<'_>) -> Result<Model, SiError> {
    let beta = beta_of(query.temperature, query.boltzmann)?;
    if !query.hbar.is_finite() || !greater(query.hbar, 0.0) {
        return Err(KembleRefusal::Hbar { value: query.hbar }.into());
    }
    if !query.reactant_energy.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "reactant" }.into());
    }
    let n = query.coordinate.len();
    if n == 0 || n != query.masses.len() {
        return Err(KembleRefusal::Dimension {
            coordinates: n,
            masses: query.masses.len(),
        }
        .into());
    }
    for (index, &coordinate) in query.coordinate.iter().enumerate() {
        if !coordinate.is_finite() {
            return Err(KembleRefusal::Coordinate {
                index,
                value: coordinate,
            }
            .into());
        }
    }
    let (inv_sqrt_point, inv_sqrt) = inv_sqrts(query.masses)?;
    let point = PesPoint::new(pes);
    let check = IndexCheck::first_order().with_lowest(n);
    let report = index_at(&point, ArrayView1::from(query.coordinate), check)
        .map_err(|err| SiError::runtime(format!("rgsaddle index: {err}")))?;
    if report.negative != 1 {
        return Err(SiError::Index {
            expected: 1,
            found: report.negative,
            flow: None,
            projected_hvps: None,
            flow_hvps: None,
        });
    }
    let mut pes = point.into_pes()?;
    let energy = barrier_energy(&mut pes, query.coordinate)?;
    check_height(energy.0, energy.1, query.reactant_energy)?;
    let (omega, x_ff) = anharmonic_constant(
        &mut pes,
        query.coordinate,
        &inv_sqrt_point,
        &inv_sqrt,
        Interval::from(query.hbar),
    )?;
    Ok(Model {
        barrier: energy.0,
        omega,
        x_ff,
        hbar: Interval::from(query.hbar),
        beta,
    })
}

fn greater(left: f64, right: f64) -> bool {
    matches!(left.partial_cmp(&right), Some(std::cmp::Ordering::Greater))
}

fn less(left: f64, right: f64) -> bool {
    matches!(left.partial_cmp(&right), Some(std::cmp::Ordering::Less))
}

fn greater_eq(left: f64, right: f64) -> bool {
    matches!(
        left.partial_cmp(&right),
        Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
    )
}

fn less_eq(left: f64, right: f64) -> bool {
    matches!(
        left.partial_cmp(&right),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    )
}

fn beta_of(temperature: f64, boltzmann: f64) -> Result<Interval, SiError> {
    if !temperature.is_finite() || !greater(temperature, 0.0) {
        return Err(KembleRefusal::Temperature { value: temperature }.into());
    }
    if !boltzmann.is_finite() || !greater(boltzmann, 0.0) {
        return Err(KembleRefusal::Boltzmann { value: boltzmann }.into());
    }
    let beta = Interval::from(1.0) / (Interval::from(boltzmann) * Interval::from(temperature));
    if !beta.is_bounded() || !greater(beta.inf(), 0.0) {
        return Err(KembleRefusal::NonFinite { what: "beta" }.into());
    }
    Ok(beta)
}

fn barrier_energy<P: Pes>(pes: &mut P, coordinate: &[f64]) -> Result<(Interval, f64), SiError> {
    let got = pes.evaluate(coordinate, 1, coordinate.len(), 0);
    let Some(&energy) = got.energy.first() else {
        return Err(KembleRefusal::NonFinite { what: "energy" }.into());
    };
    if !energy.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "energy" }.into());
    }
    let enclosed = Interval::new(energy.next_down(), energy.next_up());
    if !enclosed.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "energy" }.into());
    }
    Ok((enclosed, energy))
}

fn check_height(barrier: Interval, nominal: f64, reactant: f64) -> Result<(), SiError> {
    if greater(reactant, nominal) {
        return Err(KembleRefusal::ReactantAbove {
            energy: reactant,
            barrier: nominal,
        }
        .into());
    }
    if !greater(barrier.inf(), reactant) {
        return Err(KembleRefusal::Barrier {
            height: nominal - reactant,
        }
        .into());
    }
    Ok(())
}

fn inv_sqrts(masses: &[f64]) -> Result<(Vec<f64>, Vec<Interval>), SiError> {
    let mut point = Vec::with_capacity(masses.len());
    let mut enclosed = Vec::with_capacity(masses.len());
    for (index, &mass) in masses.iter().enumerate() {
        if !mass.is_normal() || !greater(mass, 0.0) {
            return Err(KembleRefusal::Mass { index, value: mass }.into());
        }
        let inv = Interval::from(1.0) / Interval::from(mass).sqrt();
        if !inv.is_bounded() || !greater(inv.inf(), 0.0) {
            return Err(KembleRefusal::Mass { index, value: mass }.into());
        }
        point.push(1.0 / mass.sqrt());
        enclosed.push(inv);
    }
    Ok((point, enclosed))
}

fn anharmonic_constant<P: Pes>(
    pes: &mut P,
    coordinate: &[f64],
    inv_sqrt_point: &[f64],
    inv_sqrt: &[Interval],
    hbar: Interval,
) -> Result<(Interval, Interval), SiError> {
    let n = coordinate.len();
    let mut hessian = vec![Interval::from(0.0); n * n];
    for column in 0..n {
        let mut direction = vec![0.0; n];
        direction[column] = inv_sqrt_point[column];
        let product = pes.directional(coordinate, &direction)?;
        let radius = jet_radius(&product)?;
        if product.value.len() != n {
            return Err(KembleRefusal::NonFinite { what: "hessian" }.into());
        }
        for row in 0..n {
            let sample = widened_component(product.value[row], radius)?;
            hessian[row * n + column] = sample * inv_sqrt[row];
        }
    }
    for row in 0..n {
        for column in (row + 1)..n {
            let hull = hessian[row * n + column].convex_hull(hessian[column * n + row]);
            hessian[row * n + column] = hull;
            hessian[column * n + row] = hull;
        }
    }
    let mut midpoint = vec![0.0; n * n];
    for (slot, entry) in midpoint.iter_mut().enumerate() {
        let value = hessian[slot].mid();
        if !value.is_finite() {
            return Err(KembleRefusal::NonFinite { what: "hessian" }.into());
        }
        *entry = value;
    }
    let (values, vectors) = linalg::eigh(&midpoint, n)?;
    let mode = negative_mode(&values, &vectors, n)?;
    let lambda = rayleigh_enclosure(&hessian, &mode)?;
    if !less(lambda.sup(), 0.0) {
        return Err(KembleRefusal::Omega {
            value: lambda.mid(),
        }
        .into());
    }
    let omega = (-lambda).sqrt();
    if !omega.is_bounded() || !greater(omega.inf(), 0.0) {
        return Err(KembleRefusal::Omega {
            value: lambda.mid(),
        }
        .into());
    }
    let mut direction = vec![0.0; n];
    for row in 0..n {
        direction[row] = mode[row] * inv_sqrt_point[row];
    }
    let product = pes.directional(coordinate, &direction)?;
    let radius = jet_radius(&product)?;
    if product.cubic.len() != n || product.quartic.len() != n {
        return Err(KembleRefusal::NonFinite { what: "jet" }.into());
    }
    let f3 = widened_dot(&direction, &product.cubic, radius)?;
    let f4 = widened_dot(&direction, &product.quartic, radius)?;
    let x_ff = x_ff_of(f3, f4, omega, hbar)?;
    Ok((omega, x_ff))
}

fn jet_radius(product: &DirectionalProduct) -> Result<f64, SiError> {
    let radius = product.roundoff();
    if !radius.is_finite() || !greater_eq(radius, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "roundoff" }.into());
    }
    Ok(radius)
}

fn widened_component(sample: f64, radius: f64) -> Result<Interval, SiError> {
    if !sample.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "hessian" }.into());
    }
    let enclosed = Interval::from(sample) + Interval::new(-radius, radius);
    if !enclosed.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "hessian" }.into());
    }
    Ok(enclosed)
}

fn widened_dot(direction: &[f64], values: &[f64], radius: f64) -> Result<Interval, SiError> {
    if direction.len() != values.len() {
        return Err(KembleRefusal::NonFinite { what: "jet" }.into());
    }
    let slop = Interval::new(-radius, radius);
    let mut acc = Interval::from(0.0);
    for (&component, &sample) in direction.iter().zip(values.iter()) {
        if !component.is_finite() || !sample.is_finite() {
            return Err(KembleRefusal::NonFinite { what: "jet" }.into());
        }
        acc += Interval::from(component) * (Interval::from(sample) + slop);
    }
    if !acc.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "jet" }.into());
    }
    Ok(acc)
}

fn negative_mode(values: &[f64], vectors: &[f64], n: usize) -> Result<Vec<f64>, SiError> {
    if values.len() != n || vectors.len() != n * n {
        return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
    }
    let mut negative = 0usize;
    for &value in values {
        if !value.is_finite() {
            return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
        }
        if less(value, NEGATIVE_CUTOFF) {
            negative += 1;
        }
    }
    if negative != 1 || !less(values[0], NEGATIVE_CUTOFF) {
        return Err(SiError::Index {
            expected: 1,
            found: negative,
            flow: None,
            projected_hvps: None,
            flow_hvps: None,
        });
    }
    let mut mode = vec![0.0; n];
    let mut norm_sq = 0.0;
    for row in 0..n {
        let component = vectors[row * n];
        if !component.is_finite() {
            return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
        }
        mode[row] = component;
        norm_sq += component * component;
    }
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || !greater(norm, 0.0) {
        return Err(KembleRefusal::Omega { value: values[0] }.into());
    }
    for component in &mut mode {
        *component /= norm;
    }
    Ok(mode)
}

fn rayleigh_enclosure(hessian: &[Interval], mode: &[f64]) -> Result<Interval, SiError> {
    let n = mode.len();
    let mut image = vec![Interval::from(0.0); n];
    for row in 0..n {
        let mut acc = Interval::from(0.0);
        for column in 0..n {
            acc += hessian[row * n + column] * mode[column];
        }
        image[row] = acc;
    }
    let mut rayleigh = Interval::from(0.0);
    for row in 0..n {
        rayleigh += image[row] * mode[row];
    }
    let mut norm_sq = Interval::from(0.0);
    for row in 0..n {
        let residual = image[row] - rayleigh * mode[row];
        norm_sq += residual.sqr();
    }
    let norm = norm_sq.sqrt();
    if !rayleigh.is_bounded() || !norm.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
    }
    let radius = norm.sup();
    if !radius.is_finite() || less(radius, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
    }
    let enclosed = rayleigh + Interval::new(-radius, radius);
    if !enclosed.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "eigenvalue" }.into());
    }
    Ok(enclosed)
}

fn x_ff_of(
    f3: Interval,
    f4: Interval,
    omega: Interval,
    hbar: Interval,
) -> Result<Interval, SiError> {
    let h2 = hbar.sqr();
    let w2 = omega.sqr();
    let w4 = w2.sqr();
    let quartic = (-f4) * h2 / (Interval::from(16.0) * w2);
    let cubic = (-Interval::from(5.0)) * f3.sqr() * h2 / (Interval::from(48.0) * w4);
    let x_ff = quartic + cubic;
    if !x_ff.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "x_ff" }.into());
    }
    Ok(x_ff)
}

fn widen(mid: f64, radius: f64) -> Result<Interval, SiError> {
    if !mid.is_finite() || !radius.is_finite() || less(radius, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "curvature" }.into());
    }
    let enclosed = Interval::from(mid) + Interval::new(-radius, radius);
    if !enclosed.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "curvature" }.into());
    }
    Ok(enclosed)
}

fn nominal_of(model: &Model) -> Result<Nominal, SiError> {
    let nominal = Nominal {
        barrier: model.barrier.mid(),
        omega: model.omega.mid(),
        x_ff: model.x_ff.mid(),
        hbar: model.hbar.mid(),
        beta: model.beta.mid(),
    };
    if !nominal.barrier.is_finite()
        || !greater(nominal.omega, 0.0)
        || !greater(nominal.hbar, 0.0)
        || !greater(nominal.beta, 0.0)
        || !nominal.x_ff.is_finite()
    {
        return Err(KembleRefusal::NonFinite { what: "nominal" }.into());
    }
    Ok(nominal)
}

fn pi_box() -> Interval {
    let pi = std::f64::consts::PI;
    Interval::new(pi.next_down(), pi.next_up())
}

fn radicand_at(model: &Model, energy: Interval) -> Interval {
    let delta = model.barrier - energy;
    let weight = (model.hbar * model.omega).sqr();
    Interval::from(1.0) + (Interval::from(4.0) * model.x_ff * delta) / weight
}

/// Negative corner of the curvature box.
///
/// A corner counts when the round-to-nearest radicand
/// `1 + 4 x_FF (V - E) / (hbar Omega)^2` is negative, or when the outward
/// quotient `(hbar Omega)^2 + 4 x_FF (V - E)` over `(hbar Omega)^2` has
/// `sup < 0`. `mul_add` keeps that sum as one outward interval. An exact
/// zero, whose upper bound is zero, stays off this path.
fn corner_radicand_is_negative(model: &Model, energy: f64) -> bool {
    let xs = [model.x_ff.inf(), model.x_ff.sup()];
    let barriers = [model.barrier.inf(), model.barrier.sup()];
    let hbars = [model.hbar.inf(), model.hbar.sup()];
    let omegas = [model.omega.inf(), model.omega.sup()];
    for &x_ff in &xs {
        for &barrier in &barriers {
            let delta_rn = barrier - energy;
            let delta = Interval::from(barrier) - Interval::from(energy);
            for &hbar in &hbars {
                for &omega in &omegas {
                    let weight_rn = (hbar * omega) * (hbar * omega);
                    if weight_rn.is_finite() && greater(weight_rn, 0.0) {
                        let radicand_rn = 1.0 + 4.0 * x_ff * delta_rn / weight_rn;
                        if radicand_rn.is_finite() && less(radicand_rn, 0.0) {
                            return true;
                        }
                    }
                    let factor = Interval::from(hbar) * Interval::from(omega);
                    let weight = factor.sqr();
                    if !weight.is_bounded() || !greater(weight.inf(), 0.0) {
                        continue;
                    }
                    let scaled = Interval::from(4.0) * Interval::from(x_ff) * delta;
                    let numer = factor.mul_add(factor, scaled);
                    if !numer.is_bounded() {
                        continue;
                    }
                    let outward = numer / weight;
                    if outward.is_bounded() && outward.sup() < 0.0 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn classify(model: &Model, energy: f64) -> Result<Rad, SiError> {
    if !energy.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "energy" }.into());
    }
    let radicand = radicand_at(model, Interval::from(energy));
    if !radicand.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "radicand" }.into());
    }
    if radicand.sup() < 0.0 || corner_radicand_is_negative(model, energy) {
        Ok(Rad::Negative)
    } else if radicand.inf() > 0.0 {
        Ok(Rad::Certified)
    } else {
        Ok(Rad::Straddle)
    }
}

fn positive_branch(model: &Model) -> Result<f64, SiError> {
    let x_ff = if model.x_ff.mid() > 0.0 {
        model.x_ff.mid()
    } else {
        model.x_ff.sup()
    };
    if !greater(x_ff, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "branch" }.into());
    }
    let weight = (model.hbar * model.omega).sqr();
    let branch = model.barrier + weight / (Interval::from(4.0) * Interval::from(x_ff));
    if !branch.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "branch" }.into());
    }
    Ok(branch.mid())
}

fn thermal_end(model: &Model) -> Result<f64, SiError> {
    let end = model.barrier + Interval::from(TAIL_NATS) / model.beta;
    if !end.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "tail" }.into());
    }
    let upper = end.sup();
    if !upper.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "tail" }.into());
    }
    Ok(upper)
}

fn certified_start(model: &Model, left: f64, right: f64) -> Result<f64, SiError> {
    match classify(model, left)? {
        Rad::Negative => Err(KembleRefusal::Radicand { energy: left }.into()),
        Rad::Certified => Ok(left),
        Rad::Straddle => search_certified(model, left, right),
    }
}

fn search_certified(model: &Model, left: f64, right: f64) -> Result<f64, SiError> {
    let mut step = (right - left) * 1.0e-12;
    if !greater(step, 0.0) {
        return Err(KembleRefusal::Radicand { energy: left }.into());
    }
    let mut cursor = left;
    for _ in 0..80 {
        let next = cursor + step;
        if !less(next, right) {
            return Err(KembleRefusal::Radicand { energy: left }.into());
        }
        match classify(model, next)? {
            Rad::Negative => return Err(KembleRefusal::Radicand { energy: next }.into()),
            Rad::Certified => return bisect_certified(model, cursor, next),
            Rad::Straddle => {
                cursor = next;
                step *= 2.0;
            }
        }
    }
    Err(KembleRefusal::Radicand { energy: left }.into())
}

/// Sixty steps of a three-way radicand class. A negative class is an error
/// and the result is the high end. It stays separate from the sign brackets
/// and the predicate searches.
fn bisect_certified(model: &Model, mut low: f64, mut high: f64) -> Result<f64, SiError> {
    for _ in 0..60 {
        let Some(mid) = separated(low, high) else {
            return Ok(high);
        };
        match classify(model, mid)? {
            Rad::Negative => return Err(KembleRefusal::Radicand { energy: mid }.into()),
            Rad::Certified => high = mid,
            Rad::Straddle => low = mid,
        }
    }
    Ok(high)
}

fn blocks_branch(z: Rect) -> bool {
    if !z.is_bounded() {
        return true;
    }
    z.im.inf() <= 0.0 && z.im.sup() >= 0.0 && z.re.inf() <= 0.0
}

fn contains_zero(z: Rect) -> bool {
    z.re.inf() <= 0.0 && z.re.sup() >= 0.0 && z.im.inf() <= 0.0 && z.im.sup() >= 0.0
}

fn log_one_plus_exp(w: Rect) -> Option<Rect> {
    if !w.is_bounded() {
        return None;
    }
    let logged = if w.re.inf() >= 0.0 {
        let inside = Rect::from(1.0) + (-w).exp();
        if !inside.is_bounded() || blocks_branch(inside) {
            return None;
        }
        let log_inside = inside.log();
        if !log_inside.is_bounded() {
            return None;
        }
        w + log_inside
    } else {
        let inside = Rect::from(1.0) + w.exp();
        if !inside.is_bounded() || blocks_branch(inside) {
            return None;
        }
        let log_inside = inside.log();
        if !log_inside.is_bounded() {
            return None;
        }
        log_inside
    };
    if logged.is_bounded() {
        Some(logged)
    } else {
        None
    }
}

fn log_integrand(model: &Model, energy: Rect) -> Option<Rect> {
    if !energy.is_bounded() {
        return None;
    }
    let delta = Rect::from(model.barrier) - energy;
    let weight = (model.hbar * model.omega).sqr();
    let radicand = Rect::from(1.0) + Rect::from(model.x_ff) * delta * 4.0 / Rect::from(weight);
    if blocks_branch(radicand) {
        return None;
    }
    let root = radicand.sqrt();
    if !root.is_bounded() {
        return None;
    }
    let action = (delta * 2.0) / (Rect::from(1.0) + root) * Rect::from(pi_box())
        / Rect::from(model.hbar * model.omega);
    if !action.is_bounded() {
        return None;
    }
    let log_p = -log_one_plus_exp(action * 2.0)?;
    let boltzmann = (energy - Rect::from(model.barrier)) * Rect::from(model.beta);
    let value = log_p - boltzmann;
    if value.is_bounded() {
        Some(value)
    } else {
        None
    }
}

fn real_integrand(model: &Model, energy: Interval) -> Option<Interval> {
    let value = log_integrand(model, Rect::from(energy))?.exp();
    if !value.is_bounded() {
        return None;
    }
    let leak = value.im.mag();
    if !leak.is_finite() || leak < 0.0 {
        return None;
    }
    let real = value.re + Interval::new(-leak, leak);
    if real.is_bounded() {
        Some(real)
    } else {
        None
    }
}

fn modulus_on(model: &Model, energy: Rect) -> Option<f64> {
    let logged = log_integrand(model, energy)?;
    let modulus = rgsafemath_core::exp_certified(logged.re);
    if !modulus.is_bounded() {
        return None;
    }
    let upper = modulus.sup();
    if upper.is_finite() && upper >= 0.0 {
        Some(upper)
    } else {
        None
    }
}

struct PanelSum {
    quad: Interval,
    rem: f64,
}

fn panel_quadrature(model: &Model, a: f64, b: f64) -> Option<Interval> {
    let width = b - a;
    if !greater(width, 0.0) {
        return None;
    }
    let centre = a + 0.5 * width;
    let pair = gauss_jacobi_quad::gauss_legendre_two_point(centre, width).ok()?;
    let a_i = Interval::from(a);
    let b_i = Interval::from(b);
    let half = (b_i - a_i) / Interval::from(2.0);
    let centre_i = (a_i + b_i) / Interval::from(2.0);
    let offset = half / Interval::from(3.0).sqrt();
    let math_nodes = [centre_i - offset, centre_i + offset];
    let mut acc = Interval::from(0.0);
    for (index, (node, weight)) in pair.iter().enumerate() {
        let x = math_nodes[index].convex_hull(Interval::from(*node));
        let w = half.convex_hull(Interval::from(*weight));
        let value = real_integrand(model, x)?;
        acc += w * value;
    }
    if acc.is_bounded() {
        Some(acc)
    } else {
        None
    }
}

struct Ellipse {
    half: Interval,
    centre: Interval,
    cosh: Interval,
    sinh: Interval,
    left: Rect,
    right: Rect,
}

fn segment_distance(a: f64, b: f64, re: f64, im: f64) -> f64 {
    let closest = if re < a {
        a
    } else if re > b {
        b
    } else {
        re
    };
    let dr = closest - re;
    (dr * dr + im * im).sqrt()
}

fn clearance(model: &Model, a: f64, b: f64) -> f64 {
    let barrier = model.barrier.mid();
    let omega = model.omega.mid();
    let hbar = model.hbar.mid();
    let x_ff = model.x_ff.mid();
    let mut gap = f64::INFINITY;
    for step in [0.5_f64, 1.5, 2.5, 3.5] {
        for sign in [-1.0, 1.0] {
            let order = sign * step;
            let re = barrier + x_ff * order * order;
            let im = -hbar * omega * order;
            let distance = segment_distance(a, b, re, im);
            if distance < gap {
                gap = distance;
            }
        }
    }
    if x_ff < 0.0 {
        let weight = (hbar * omega) * (hbar * omega);
        let branch = barrier + weight / (4.0 * x_ff);
        let distance = segment_distance(a, b, branch, 0.0);
        if distance < gap {
            gap = distance;
        }
    }
    gap
}

fn ellipse_point(ellipse: &Ellipse, lower: f64, upper: f64) -> Option<Rect> {
    if !greater(upper, lower) {
        return None;
    }
    let angle = Interval::new(lower, upper);
    let t = Rect::new(
        ellipse.cosh * rgsafemath_core::cos_certified(angle),
        ellipse.sinh * rgsafemath_core::sin_certified(angle),
    );
    if t.is_bounded() {
        Some(t)
    } else {
        None
    }
}

fn kernel_coeff(order: u32) -> Interval {
    let odd = Interval::from((2 * order + 1) as f64);
    let mut power = Interval::from(1.0);
    let three = Interval::from(3.0);
    for _ in 0..order {
        power *= three;
    }
    Interval::from(2.0) * (Interval::from(1.0) / odd - Interval::from(1.0) / power)
}

fn scale_rect(value: Rect, factor: Interval) -> Rect {
    Rect::new(value.re * factor, value.im * factor)
}

/// Kernel `log((t+1)/(t-1)) - 2t/(t^2 - 1/3)` with the `1/t` and `1/t^3`
/// terms cancelled. Valid for `|t| > 1`.
fn kernel_series(t: Rect) -> Option<Rect> {
    let radius2 = t.re.sqr() + t.im.sqr();
    if !greater(radius2.inf(), 1.0) {
        return None;
    }
    let r2 = (1.0 / radius2.inf()).next_up();
    if !less(r2, 1.0) {
        return None;
    }
    let u = t.recip();
    let u2 = u * u;
    let mut power = u2 * u2 * u;
    if !power.is_bounded() {
        return None;
    }
    let mut sum = Rect::from(0.0);
    const LAST: u32 = 14;
    for order in 2..=LAST {
        sum = sum + scale_rect(power, kernel_coeff(order));
        power = power * u2;
        if !sum.is_bounded() || !power.is_bounded() {
            return None;
        }
    }
    let degree = (2 * LAST + 3) as f64;
    let tail = (2.0 * power.mag() / (degree * (1.0 - r2))).next_up();
    if !tail.is_finite() || !greater_eq(tail, 0.0) {
        return None;
    }
    let pad = Interval::new(-tail, tail);
    let value = Rect::new(sum.re + pad, sum.im + pad);
    if value.is_bounded() {
        Some(value)
    } else {
        None
    }
}

fn kernel_direct(t: Rect, left_node: Rect, right_node: Rect) -> Option<f64> {
    let ratio = (t + 1.0) / (t - 1.0);
    if blocks_branch(ratio) {
        return None;
    }
    let log_ratio = ratio.log();
    let left = t - left_node;
    let right = t - right_node;
    if !log_ratio.is_bounded() || contains_zero(left) || contains_zero(right) {
        return None;
    }
    let kernel = log_ratio - left.recip() - right.recip();
    if !kernel.is_bounded() {
        return None;
    }
    let magnitude = kernel.mag();
    if magnitude.is_finite() && magnitude >= 0.0 {
        Some(magnitude)
    } else {
        None
    }
}

fn kernel_mag(t: Rect, left_node: Rect, right_node: Rect) -> Option<f64> {
    let radius2 = t.re.sqr() + t.im.sqr();
    if radius2.inf() >= 1.44 {
        let value = kernel_series(t)?;
        let magnitude = value.mag();
        if magnitude.is_finite() && magnitude >= 0.0 {
            return Some(magnitude);
        }
        return None;
    }
    kernel_direct(t, left_node, right_node)
}

fn refine_kernel(ellipse: &Ellipse, lower: f64, upper: f64, depth: u32) -> Option<f64> {
    let direct = ellipse_point(ellipse, lower, upper)
        .and_then(|point| kernel_mag(point, ellipse.left, ellipse.right));
    if let Some(magnitude) = direct {
        if magnitude <= 0.2 || depth >= 5 {
            return Some(magnitude);
        }
    }
    if depth >= 5 {
        return direct;
    }
    let mid = 0.5 * (lower + upper);
    if !greater(mid, lower) || !less(mid, upper) {
        return direct;
    }
    match (
        refine_kernel(ellipse, lower, mid, depth + 1),
        refine_kernel(ellipse, mid, upper, depth + 1),
    ) {
        (Some(left), Some(right)) => Some(if left > right { left } else { right }),
        _ => direct,
    }
}

fn kernel_envelope(ellipse: &Ellipse) -> Option<f64> {
    let end = (pi_box() * Interval::from(2.0)).sup();
    const ARCS: u32 = 36;
    let mut peak = 0.0;
    let mut lower = 0.0;
    for index in 0..ARCS {
        let upper = if index + 1 == ARCS {
            end
        } else {
            end * (index as f64 + 1.0) / (ARCS as f64)
        };
        let magnitude = refine_kernel(ellipse, lower, upper, 0)?;
        if magnitude > peak {
            peak = magnitude;
        }
        lower = upper;
    }
    if peak.is_finite() && peak >= 0.0 {
        Some(peak)
    } else {
        None
    }
}

fn refine_modulus(
    ellipse: &Ellipse,
    model: &Model,
    lower: f64,
    upper: f64,
    depth: u32,
) -> Option<f64> {
    let point = ellipse_point(ellipse, lower, upper)?;
    let z = Rect::from(ellipse.centre) + Rect::from(ellipse.half) * point;
    if !z.is_bounded() {
        return None;
    }
    let attempt = modulus_on(model, z);
    if attempt.is_some() {
        return attempt;
    }
    if depth >= 3 {
        return attempt;
    }
    let mid = 0.5 * (lower + upper);
    if !greater(mid, lower) || !less(mid, upper) {
        return attempt;
    }
    match (
        refine_modulus(ellipse, model, lower, mid, depth + 1),
        refine_modulus(ellipse, model, mid, upper, depth + 1),
    ) {
        (Some(left), Some(right)) => Some(if left > right { left } else { right }),
        _ => attempt,
    }
}

fn modulus_envelope(ellipse: &Ellipse, model: &Model) -> Option<f64> {
    let end = (pi_box() * Interval::from(2.0)).sup();
    const ARCS: u32 = 16;
    let mut peak = 0.0;
    let mut lower = 0.0;
    for index in 0..ARCS {
        let upper = if index + 1 == ARCS {
            end
        } else {
            end * (index as f64 + 1.0) / (ARCS as f64)
        };
        let magnitude = refine_modulus(ellipse, model, lower, upper, 0)?;
        if magnitude > peak {
            peak = magnitude;
        }
        lower = upper;
    }
    if peak.is_finite() && peak > 0.0 {
        Some(peak)
    } else {
        None
    }
}

fn make_ellipse(a: f64, b: f64, mu: f64) -> Option<Ellipse> {
    let half = (Interval::from(b) - Interval::from(a)) / Interval::from(2.0);
    let centre = (Interval::from(a) + Interval::from(b)) / Interval::from(2.0);
    let mu_i = Interval::from(mu);
    let cosh = mu_i.cosh();
    let sinh = mu_i.sinh();
    if !half.is_bounded() || !cosh.is_bounded() || !sinh.is_bounded() {
        return None;
    }
    let inv_sqrt3 = Interval::from(1.0) / Interval::from(3.0).sqrt();
    Some(Ellipse {
        half,
        centre,
        cosh,
        sinh,
        left: Rect::from(-inv_sqrt3),
        right: Rect::from(inv_sqrt3),
    })
}

struct KernelSlot {
    ratio: f64,
    mu: f64,
    value: f64,
}

fn kernel_slots() -> &'static [KernelSlot] {
    use std::sync::OnceLock;
    static SLOTS: OnceLock<Vec<KernelSlot>> = OnceLock::new();
    SLOTS.get_or_init(|| {
        let mut slots = Vec::new();
        for ratio in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0] {
            let mu = asinh_ratio(ratio);
            let Some(ellipse) = make_ellipse(-1.0, 1.0, mu) else {
                continue;
            };
            let Some(value) = kernel_envelope(&ellipse) else {
                continue;
            };
            slots.push(KernelSlot { ratio, mu, value });
        }
        slots
    })
}

fn remainder_with_kernel(model: &Model, a: f64, b: f64, mu: f64, kernel: f64) -> Option<f64> {
    if !kernel.is_finite() || !greater_eq(kernel, 0.0) {
        return None;
    }
    let ellipse = make_ellipse(a, b, mu)?;
    let modulus = modulus_envelope(&ellipse, model)?;
    let factor = ellipse.half * ellipse.cosh * Interval::from(modulus) * Interval::from(kernel);
    if !factor.is_bounded() {
        return None;
    }
    let upper = factor.sup();
    if upper.is_finite() && upper >= 0.0 {
        Some(upper.next_up())
    } else {
        None
    }
}

fn asinh_ratio(ratio: f64) -> f64 {
    rgsafemath_core::ln_certified(ratio + (ratio * ratio + 1.0).sqrt())
}

fn best_remainder(model: &Model, a: f64, b: f64, target: f64) -> Option<f64> {
    let half = 0.5 * (b - a);
    let gap = clearance(model, a, b);
    if !greater(half, 0.0) || !gap.is_finite() || !greater(gap, 0.0) {
        return None;
    }
    let max_ratio = 0.35 * gap / half;
    if !greater(max_ratio, 0.25) {
        return None;
    }
    let mut best: Option<f64> = None;
    let mut tried = 0u32;
    for slot in kernel_slots().iter().rev() {
        if !less_eq(slot.ratio, max_ratio) || !greater(slot.ratio, 0.25) {
            continue;
        }
        tried += 1;
        if let Some(rem) = remainder_with_kernel(model, a, b, slot.mu, slot.value) {
            if rem <= target {
                return Some(rem);
            }
            best = Some(match best {
                Some(current) if current < rem => current,
                _ => rem,
            });
        }
        if tried == 3 {
            break;
        }
    }
    best
}

fn certify(model: &Model, a: f64, b: f64, target: f64) -> Option<PanelSum> {
    if !matches!(classify(model, a).ok()?, Rad::Certified) {
        return None;
    }
    if !matches!(classify(model, b).ok()?, Rad::Certified) {
        return None;
    }
    let quad = panel_quadrature(model, a, b)?;
    let room = target - quad.wid();
    if !greater(room, 0.0) {
        return None;
    }
    let rem = best_remainder(model, a, b, room * 0.5)?;
    Some(PanelSum { quad, rem })
}

fn separated(a: f64, b: f64) -> Option<f64> {
    let mid = a + (b - a) * 0.5;
    if mid > a && mid < b {
        Some(mid)
    } else {
        None
    }
}

fn boltzmann_integral(model: &Model, a: f64, b: f64) -> Option<f64> {
    let left = (-model.beta * (Interval::from(a) - model.barrier)).exp();
    let right = (-model.beta * (Interval::from(b) - model.barrier)).exp();
    let integrated = (left - right) / model.beta;
    if integrated.is_bounded() && integrated.sup() >= 0.0 {
        Some(integrated.sup().next_up())
    } else {
        None
    }
}

fn majorant_exponent(model: &Model, lambda: f64, energy: f64) -> Option<f64> {
    let shift = Interval::from(energy);
    let expo = -Interval::from(lambda) * (Interval::from(model.barrier.inf()) - shift)
        + Interval::from(model.beta.sup()) * (Interval::from(model.barrier.sup()) - shift);
    if expo.is_bounded() {
        Some(expo.sup())
    } else {
        None
    }
}

/// Integral of a parabolic transmission majorant on a panel at or below the barrier.
fn theta_majorant(model: &Model, a: f64, b: f64) -> Option<f64> {
    if model.x_ff.sup() > 0.0 || b > model.barrier.inf() {
        return None;
    }
    let denom = (model.hbar * model.omega).sup();
    let pi_lo = pi_box().inf();
    if !greater(denom, 0.0) || !greater(pi_lo, 0.0) {
        return None;
    }
    let lambda = (2.0 * pi_lo / denom).next_down();
    if !greater(lambda, 0.0) {
        return None;
    }
    let left = majorant_exponent(model, lambda, a)?;
    let right = majorant_exponent(model, lambda, b)?;
    let peak = if left > right { left } else { right };
    let upper = Interval::from(peak).exp() * (Interval::from(b) - Interval::from(a));
    if upper.is_bounded() && upper.sup() >= 0.0 {
        Some(upper.sup().next_up())
    } else {
        None
    }
}

fn analytic_upper(model: &Model, a: f64, b: f64) -> Option<f64> {
    let bolt = boltzmann_integral(model, a, b);
    let theta = theta_majorant(model, a, b);
    match (bolt, theta) {
        (Some(left), Some(right)) => Some(if left < right { left } else { right }),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    }
}

fn range_score(nominal: &Nominal, a: f64, b: f64) -> f64 {
    let mut peak = 0.0;
    for fraction in [0.0, 0.5, 1.0] {
        let energy = a + (b - a) * fraction;
        match point_integrand(nominal, energy) {
            Some(value) => {
                if value > peak {
                    peak = value;
                }
            }
            None => return f64::MAX,
        }
    }
    peak * (b - a)
}

fn integrate_range(
    model: &Model,
    nominal: &Nominal,
    a: f64,
    b: f64,
    tol: f64,
    depth: u32,
    count: &mut u32,
) -> Result<Interval, SiError> {
    *count += 1;
    if *count > MAX_PANELS {
        return Err(KembleRefusal::Panels.into());
    }
    if !greater(tol, 0.0) || !tol.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "integral" }.into());
    }
    if let Some(upper) = analytic_upper(model, a, b) {
        if upper <= tol {
            return Ok(Interval::new(0.0, upper));
        }
    }
    if let Some(panel) = certify(model, a, b, tol) {
        let covered = panel.quad + Interval::new(-panel.rem, panel.rem);
        if covered.is_bounded() && covered.wid() <= tol {
            return Ok(covered);
        }
    }
    if depth >= MAX_DEPTH {
        return uncertain_piece(model, a, b);
    }
    let Some(mid) = separated(a, b) else {
        return uncertain_piece(model, a, b);
    };
    let left_score = range_score(nominal, a, mid);
    let right_score = range_score(nominal, mid, b);
    let (first_a, first_b, second_a, second_b) = if left_score <= right_score {
        (a, mid, mid, b)
    } else {
        (mid, b, a, mid)
    };
    let half = tol * 0.5;
    let first = integrate_range(model, nominal, first_a, first_b, half, depth + 1, count)?;
    let used = first.wid();
    let rest = if used.is_finite() && used >= 0.0 && used < tol {
        tol - used
    } else {
        half
    };
    let second = integrate_range(model, nominal, second_a, second_b, rest, depth + 1, count)?;
    let sum = first + second;
    if sum.is_bounded() {
        Ok(sum)
    } else {
        Err(KembleRefusal::NonFinite { what: "integral" }.into())
    }
}

fn integrate_body(
    model: &Model,
    nominal: &Nominal,
    a: f64,
    b: f64,
    budget: f64,
) -> Result<Interval, SiError> {
    let span = b - a;
    if !greater(span, 0.0) || !span.is_finite() || !greater(budget, 0.0) || !budget.is_finite() {
        return Err(KembleRefusal::NonFinite { what: "integral" }.into());
    }
    let mut count = 0u32;
    integrate_range(model, nominal, a, b, budget, 0, &mut count)
}

fn uncertain_piece(model: &Model, a: f64, b: f64) -> Result<Interval, SiError> {
    match classify(model, a)? {
        Rad::Negative => return Err(KembleRefusal::Radicand { energy: a }.into()),
        Rad::Certified | Rad::Straddle => {}
    }
    match classify(model, b)? {
        Rad::Negative => return Err(KembleRefusal::Radicand { energy: b }.into()),
        Rad::Certified | Rad::Straddle => {}
    }
    let upper = sliver_upper(model, a, b)?;
    Ok(Interval::new(0.0, upper))
}

fn sliver_upper(model: &Model, a: f64, b: f64) -> Result<f64, SiError> {
    let energy = Interval::new(a, b);
    let delta = model.barrier - energy;
    let radicand = radicand_at(model, energy);
    if !radicand.is_bounded() || !delta.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "sliver" }.into());
    }
    if radicand.sup() < 0.0 {
        return Err(KembleRefusal::Radicand { energy: a }.into());
    }
    let p_cap = transmission_cap(delta, radicand, model)?;
    let boltzmann = (-model.beta * (Interval::from(a) - model.barrier)).exp();
    let width = Interval::from(b) - Interval::from(a);
    let upper = width * p_cap * boltzmann;
    if !upper.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "sliver" }.into());
    }
    let value = upper.sup();
    if value.is_finite() && value >= 0.0 {
        Ok(value.next_up())
    } else {
        Err(KembleRefusal::NonFinite { what: "sliver" }.into())
    }
}

fn transmission_cap(
    delta: Interval,
    radicand: Interval,
    model: &Model,
) -> Result<Interval, SiError> {
    if !greater(delta.inf(), 0.0) || !greater_eq(radicand.sup(), 0.0) {
        return Ok(Interval::from(1.0));
    }
    let root = Interval::from(radicand.sup()).sqrt();
    let denom = model.hbar * model.omega * (Interval::from(1.0) + root);
    if !denom.is_bounded() || !greater(denom.inf(), 0.0) {
        return Ok(Interval::from(1.0));
    }
    let theta = pi_box() * Interval::from(2.0) * delta / denom;
    if !theta.is_bounded() {
        return Ok(Interval::from(1.0));
    }
    let probability = (-Interval::from(2.0) * theta).exp();
    if !probability.is_bounded() {
        return Ok(Interval::from(1.0));
    }
    if probability.sup() < 1.0 {
        Ok(probability)
    } else {
        Ok(Interval::from(1.0))
    }
}

enum BoundFail {
    Sliver { bound: f64 },
    Other(SiError),
}

fn bound_uncertain(
    model: &Model,
    a: f64,
    b: f64,
    budget: f64,
    depth: u32,
    panels: &mut u32,
) -> Result<Interval, BoundFail> {
    *panels += 1;
    let upper = sliver_upper(model, a, b).map_err(BoundFail::Other)?;
    if upper <= budget {
        return Ok(Interval::new(0.0, upper));
    }
    if *panels >= MAX_SLIVER_PANELS || depth >= MAX_SLIVER_DEPTH {
        return Err(BoundFail::Sliver { bound: upper });
    }
    let Some(mid) = separated(a, b) else {
        return Err(BoundFail::Sliver { bound: upper });
    };
    let left = match bound_uncertain(model, a, mid, budget * 0.5, depth + 1, panels) {
        Ok(value) => value,
        Err(BoundFail::Sliver { .. }) => return Err(BoundFail::Sliver { bound: upper }),
        Err(err) => return Err(err),
    };
    let right = match bound_uncertain(model, mid, b, budget * 0.5, depth + 1, panels) {
        Ok(value) => value,
        Err(BoundFail::Sliver { .. }) => return Err(BoundFail::Sliver { bound: upper }),
        Err(err) => return Err(err),
    };
    let sum = left + right;
    if sum.is_bounded() {
        Ok(sum)
    } else {
        Err(BoundFail::Other(
            KembleRefusal::NonFinite { what: "sliver" }.into(),
        ))
    }
}

fn point_integrand(nominal: &Nominal, energy: f64) -> Option<f64> {
    let delta = nominal.barrier - energy;
    let weight = (nominal.hbar * nominal.omega) * (nominal.hbar * nominal.omega);
    let radicand = 1.0 + 4.0 * nominal.x_ff * delta / weight;
    if !greater_eq(radicand, 0.0) {
        return None;
    }
    let reduced = 2.0 * delta / (1.0 + radicand.sqrt());
    let theta = std::f64::consts::PI * reduced / (nominal.hbar * nominal.omega);
    let two = 2.0 * theta;
    let log_p = if two > 0.0 {
        -two - rgsafemath_core::ln_certified(1.0 + rgsafemath_core::exp_certified(-two))
    } else {
        -rgsafemath_core::ln_certified(1.0 + rgsafemath_core::exp_certified(two))
    };
    let logged = log_p - nominal.beta * (energy - nominal.barrier);
    let value = rgsafemath_core::exp_certified(logged);
    if value.is_finite() && value >= 0.0 {
        Some(value)
    } else {
        None
    }
}

fn estimate_integral(nominal: &Nominal, a: f64, b: f64) -> f64 {
    const PANELS: u32 = 96;
    let mut sum = 0.0;
    let mut left = a;
    for index in 0..PANELS {
        let right = if index + 1 == PANELS {
            b
        } else {
            a + (b - a) * ((index as f64 + 1.0) / (PANELS as f64))
        };
        let width = right - left;
        if width > 0.0 {
            let centre = left + 0.5 * width;
            if let Ok(pair) = gauss_jacobi_quad::gauss_legendre_two_point(centre, width) {
                for (node, weight) in pair {
                    if let Some(value) = point_integrand(nominal, node) {
                        sum += weight * value;
                    }
                }
            }
        }
        left = right;
    }
    sum
}

fn tail_interval(model: &Model, start: f64) -> Result<Interval, SiError> {
    let expo = (-model.beta * (Interval::from(start) - model.barrier)).exp();
    if !expo.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "tail" }.into());
    }
    let upper = expo / model.beta;
    if !upper.is_bounded() || !greater_eq(upper.sup(), 0.0) {
        return Err(KembleRefusal::NonFinite { what: "tail" }.into());
    }
    let bound = Interval::new(0.0, upper.sup());
    if bound.is_bounded() {
        Ok(bound)
    } else {
        Err(KembleRefusal::NonFinite { what: "tail" }.into())
    }
}

fn finish(beta: Interval, total: Interval) -> Result<KembleRate, SiError> {
    if !total.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "integral" }.into());
    }
    let kappa = beta * total;
    if !kappa.is_bounded() || !greater(kappa.inf(), 0.0) {
        return Err(KembleRefusal::NonFinite { what: "kappa" }.into());
    }
    let logged = kappa.log();
    if !logged.is_bounded() {
        return Err(KembleRefusal::NonFinite { what: "ln_kappa" }.into());
    }
    let lo = logged.inf();
    let hi = logged.sup();
    let width = hi - lo;
    if !width.is_finite() || !greater_eq(width, 0.0) {
        return Err(KembleRefusal::NonFinite { what: "width" }.into());
    }
    let bar = width.next_up();
    if !less_eq(bar, WIDTH_LIMIT) {
        return Err(KembleRefusal::Enclosure { width: bar }.into());
    }
    let mid = lo + (hi - lo) * 0.5;
    let ln_kappa = if mid < lo {
        lo
    } else if mid > hi {
        hi
    } else {
        mid
    };
    Ok(KembleRate {
        ln_kappa,
        lo,
        hi,
        bar,
    })
}

fn enclose_rate(model: &Model, reactant: f64) -> Result<KembleRate, SiError> {
    if model.x_ff.sup() > 0.0 {
        let energy = positive_branch(model)?;
        return Err(KembleRefusal::Radicand { energy }.into());
    }
    let nominal = nominal_of(model)?;
    let end = thermal_end(model)?;
    if !less(reactant, end) {
        return Err(KembleRefusal::Barrier {
            height: nominal.barrier - reactant,
        }
        .into());
    }
    let start = certified_start(model, reactant, end)?;
    match classify(model, end)? {
        Rad::Certified => {}
        Rad::Negative => return Err(KembleRefusal::Radicand { energy: end }.into()),
        Rad::Straddle => return Err(KembleRefusal::Radicand { energy: end }.into()),
    }
    let scale = estimate_integral(&nominal, start, end);
    let budget = if scale > 0.0 {
        scale * RELATIVE_BUDGET
    } else {
        return Err(KembleRefusal::NonFinite { what: "estimate" }.into());
    };
    let edge = if start > reactant {
        let share = budget * (start - reactant) / (end - reactant);
        let sliver_budget = if share > 0.0 { share } else { budget };
        let mut panels = 0u32;
        match bound_uncertain(model, reactant, start, sliver_budget, 0, &mut panels) {
            Ok(value) => value,
            Err(BoundFail::Sliver { bound }) => {
                return Err(KembleRefusal::Sliver { bound }.into());
            }
            Err(BoundFail::Other(err)) => return Err(err),
        }
    } else {
        Interval::from(0.0)
    };
    let body = integrate_body(model, &nominal, start, end, budget)?;
    let tail = tail_interval(model, end)?;
    finish(model.beta, edge + body + tail)
}

#[cfg(test)]
mod panel_budget {
    use super::{integrate_body, model_from_curvature, nominal_of, KembleCurvature};

    #[test]
    fn exhausting_the_panel_budget_names_panels() {
        let model = model_from_curvature(&KembleCurvature {
            barrier: 1.0,
            barrier_radius: 0.0,
            omega: 1.0,
            omega_radius: 0.0,
            x_ff: -0.25,
            x_ff_radius: 0.0,
            hbar: 1.0,
            beta: 1.0,
            reactant_energy: 0.0,
        })
        .expect("model");
        let nominal = nominal_of(&model).expect("nominal");
        let err = integrate_body(&model, &nominal, 0.0, 0.5, 1.0e-18).expect_err("panels");
        assert_eq!(err.to_string(), "kemble_refusal:panels");
    }
}

#[cfg(test)]
mod x_ff_power {
    use super::x_ff_of;
    use maryada::{EnclosureOps, Interval, IntervalOps};

    /// `hbar = 2`, `f3 = 0.3`, `omega = 1`, `f4 = 0`.
    /// The `delta^2` coefficient of the barrier action has magnitude `0.014726`.
    #[test]
    fn cubic_coefficient_matches_the_wkb_magnitude() {
        let hbar = 2.0_f64;
        let f3 = 0.3_f64;
        let omega = 1.0_f64;
        let x_ff = x_ff_of(
            Interval::from(f3),
            Interval::from(0.0),
            Interval::from(omega),
            Interval::from(hbar),
        )
        .expect("x_ff");
        let expected = -5.0 * hbar * hbar * f3 * f3 / (48.0 * omega.powi(4));
        assert!(
            x_ff.inf() <= expected && expected <= x_ff.sup(),
            "expected {expected} outside [{}, {}]",
            x_ff.inf(),
            x_ff.sup()
        );
        let cubic_power = hbar * hbar * hbar;
        let wrong = -5.0 * cubic_power * f3 * f3 / (48.0 * omega.powi(4));
        assert!(
            wrong < x_ff.inf() || wrong > x_ff.sup(),
            "cubic hbar power {wrong} fell inside [{}, {}]",
            x_ff.inf(),
            x_ff.sup()
        );
        let magnitude = std::f64::consts::PI * (-x_ff.mid()) / (hbar.powi(3) * omega.powi(3));
        assert!(
            (magnitude - 0.014726).abs() < 5.0e-7,
            "cubic coefficient magnitude {magnitude}"
        );
    }
}
