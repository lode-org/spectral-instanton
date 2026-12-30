//! Quartic double well, V = V0 (x^2/x0^2 - 1)^2, x0 = 5 sqrt(V0).
//!
//! The splitting path scores the known kink with the Hill ratio, as
//! `run_doublewell.py` does. The same surface is also a `Pes`.

use maryada::{EnclosureOps, Interval, IntervalOps};
use rgmin::chord::{chord_newton, ChordOptions, ChordProblem, ChordStep, JacobianSource};

use crate::error::{CertifiedQuantity, SiError, Uncertified};
use crate::galerkin::{self, KrylovTrace, MinresOutcome, NodalJacobian};
use crate::harmonics;
use crate::hill::{self, HillRatio, LN_KAPPA_TARGET};
use crate::orbit::{self, DETERMINANT_RESIDUAL_FRACTION};
use crate::pes::{Pes, PesDeriv};
use crate::resurgence::StieltjesWitness;
use rgsafemath_core::{cospi_certified, exp_certified, ln_certified, tanh_certified};

const PI: f64 = std::f64::consts::PI;

#[derive(Debug, Clone)]
pub struct Well {
    pub v0: f64,
    pub x0: f64,
    pub omega2: f64,
    pub omega: f64,
    pub action: f64,
}

pub fn well(v0: f64) -> Well {
    let x0 = 5.0 * v0.sqrt();
    let omega2 = 8.0 * v0 / (x0 * x0);
    let omega = omega2.sqrt();
    let action = (4.0 / 3.0) * x0 * (2.0 * v0).sqrt();
    Well {
        v0,
        x0,
        omega2,
        omega,
        action,
    }
}

pub fn splitting(phi: f64, action: f64) -> f64 {
    let theta = (1.0 / phi) * (action / (2.0 * PI)).sqrt() * exp_certified(-action);
    2.0 * theta
}

fn half_length_omega() -> f64 {
    ln_certified(6.0 / LN_KAPPA_TARGET)
}

fn u_of(tau: f64, info: &Well) -> f64 {
    let x = info.x0 * tanh_certified(0.5 * info.omega * tau);
    (4.0 * info.v0 / info.x0.powi(4)) * (3.0 * x * x - info.x0 * info.x0)
}

pub struct Split {
    pub phi2: f64,
    pub phi: f64,
    pub splitting: f64,
    pub action: f64,
    pub nq: usize,
    pub modes: usize,
    pub kink: HillRatio,
    pub well_logdet: f64,
    pub well_tail: f64,
}

/// Periodic Hill determinant of the kink against the well, then the splitting.
pub fn spectral_splitting(v0: f64) -> Result<Split, SiError> {
    let info = well(v0);
    let l = half_length_omega() / info.omega;
    let beta = 2.0 * l;
    let mut nq = 8usize;
    let (hk, nq) = loop {
        let mut curv = vec![0.0; nq];
        for i in 0..nq {
            let tau = -l + beta * i as f64 / nq as f64;
            curv[i] = u_of(tau, &info);
        }
        match hill::hill_log_ratio_with_index::<0>(&curv, nq, 1, beta, 1, None, true) {
            Ok(hk) => break (hk, nq),
            Err(SiError::Coarse(_)) => {
                nq *= 2;
                if nq > 1 << 20 {
                    return Err(SiError::coarse("double-well window did not fit"));
                }
            }
            Err(e) => return Err(e),
        }
    };
    let modes = hk.modes;
    let constant = vec![info.omega2; nq];
    let hw = hill::hill_log_ratio_with_index::<0>(&constant, nq, 1, beta, 0, Some(modes), true)?;
    let logdet_k = hk.logdet_inst + hk.tail;
    let logdet_w = hw.logdet_inst + hw.tail;
    let phi2 = exp_certified(logdet_k - logdet_w);
    let phi = phi2.sqrt();
    Ok(Split {
        phi2,
        phi,
        splitting: splitting(phi, info.action),
        action: info.action,
        nq,
        modes,
        well_logdet: hw.logdet_inst,
        well_tail: hw.tail,
        kink: hk,
    })
}

/// Analytic quartic. `n_dof` 1 is the line. `n_dof` 3 adds the transverse spring.
#[derive(Clone, Debug)]
pub struct DoubleWell {
    pub v0: f64,
    pub k_trans: f64,
}

impl DoubleWell {
    pub fn new(v0: f64) -> Self {
        Self { v0, k_trans: 0.0 }
    }

    fn x0(&self) -> f64 {
        5.0 * self.v0.sqrt()
    }

    /// The Stieltjes witness of the static jet at the top along the line.
    ///
    /// There `J_2 = -4 V0 / x0²`, `J_4 = 24 V0 / x0⁴` and every other `J_k`
    /// vanishes, so the top is a pure quartic with `z = ε / (16 V0)`.
    pub fn top_witness(&self, epsilon: f64) -> Result<StieltjesWitness, SiError> {
        if !(self.v0 > 0.0 && epsilon > 0.0) {
            return Err(SiError::value("the quartic top needs V0 > 0 and ε > 0"));
        }
        let z = Interval::new(epsilon, epsilon)
            / (Interval::new(16.0, 16.0) * Interval::new(self.v0, self.v0));
        Ok(StieltjesWitness::QuarticTop { z })
    }

    fn one(&self, x: f64) -> (f64, f64, f64) {
        let x0 = self.x0();
        let u = x / x0;
        let energy = self.v0 * (u * u - 1.0).powi(2);
        let grad = 4.0 * self.v0 * u * (u * u - 1.0) / x0;
        let hess = 4.0 * self.v0 / (x0 * x0) * (3.0 * u * u - 1.0);
        (energy, grad, hess)
    }
}

impl Pes for DoubleWell {
    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<crate::pes::DirectionalProduct, SiError> {
        if x.len() != v.len() || x.is_empty() {
            return Err(SiError::value("double-well product length"));
        }
        let mut ops = 0u64;
        let bump = |ops: &mut u64, more: u64| -> Result<(), SiError> {
            *ops = ops
                .checked_add(more)
                .ok_or_else(|| SiError::runtime("double-well operation count wrapped"))?;
            Ok(())
        };
        let x0 = 5.0 * self.v0.sqrt();
        bump(&mut ops, 2)?;
        let u = x[0] / x0;
        bump(&mut ops, 1)?;
        let u2 = u * u;
        bump(&mut ops, 1)?;
        let three_u2 = 3.0 * u2;
        bump(&mut ops, 1)?;
        let shape = three_u2 - 1.0;
        bump(&mut ops, 1)?;
        let scale_v = 4.0 * self.v0;
        bump(&mut ops, 1)?;
        let x0_sq = x0 * x0;
        bump(&mut ops, 1)?;
        let curvature = scale_v / x0_sq * shape;
        bump(&mut ops, 2)?;
        let mut value = vec![0.0; x.len()];
        let mut cubic = vec![0.0; x.len()];
        let mut quartic = vec![0.0; x.len()];
        value[0] = curvature * v[0];
        let third = 24.0 * self.v0 * u / (x0 * x0_sq);
        let fourth = 24.0 * self.v0 / (x0_sq * x0_sq);
        cubic[0] = third * v[0] * v[0];
        quartic[0] = fourth * v[0] * v[0] * v[0];
        bump(&mut ops, 8)?;
        let mut scale = curvature.abs().max(value[0].abs());
        scale = scale.max(cubic[0].abs()).max(quartic[0].abs());
        if x.len() >= 3 && self.k_trans != 0.0 {
            value[1] = self.k_trans * v[1];
            value[2] = self.k_trans * v[2];
            bump(&mut ops, 2)?;
            scale = scale.max(value[1].abs()).max(value[2].abs());
        }
        Ok(crate::pes::DirectionalProduct {
            value,
            cubic,
            quartic,
            ops,
            scale,
        })
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        if x.len() != v.len() || x.is_empty() {
            return Err(SiError::value("double-well product length"));
        }
        let mut out = vec![0.0; x.len()];
        let (_, _, curvature) = self.one(x[0]);
        out[0] = curvature * v[0];
        if x.len() >= 3 && self.k_trans != 0.0 {
            out[1] = self.k_trans * v[1];
            out[2] = self.k_trans * v[2];
        }
        Ok(out)
    }

    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut energy = vec![0.0; n_geom];
        let mut gradient = vec![0.0; n_geom * n_dof];
        let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
        for g in 0..n_geom {
            let x = xs[g * n_dof];
            let (e, gx, hx) = self.one(x);
            energy[g] = e;
            gradient[g * n_dof] = gx;
            hessian[(g * n_dof) * n_dof] = hx;
            if n_dof >= 3 && self.k_trans != 0.0 {
                for c in 1..3 {
                    let q = xs[g * n_dof + c];
                    energy[g] += 0.5 * self.k_trans * q * q;
                    gradient[g * n_dof + c] = self.k_trans * q;
                    let p = (g * n_dof + c) * n_dof + c;
                    hessian[p] = self.k_trans;
                }
            }
        }
        PesDeriv {
            energy,
            gradient: if deriv >= 1 { Some(gradient) } else { None },
            hessian: if deriv >= 2 { Some(hessian) } else { None },
        }
    }
}

/// Atomic mass unit in electron masses. The same factor the CPMD host uses
/// when it reads a `.con` file (pending rgpot #190/#192 for
/// `DALTON_IN_ELECTRON_MASSES`).
pub const AMU_IN_ELECTRON_MASSES: f64 = 1822.8885;

/// Quartic double well along `x`, with `y` bound to `x²` by a spring whose
/// curvature is the well's own curvature at the minimum.
///
/// Both Cartesian coordinates move on the instanton, and they are not
/// proportional, so the mass-weighted speed is the radial square root.
#[derive(Clone, Debug)]
pub struct CoupledWell {
    v0: f64,
    ledger: Option<crate::SurfaceLedger>,
    phase: crate::Phase,
}

/// A Newton orbit of [`CoupledWell`] whose residual is inside the action tolerance.
#[derive(Clone, Debug)]
pub struct CoupledOrbit {
    pub coeff: Vec<f64>,
    pub k_count: usize,
    pub masses: Vec<f64>,
    pub index: i32,
}

impl CoupledWell {
    pub fn new(v0: f64) -> Self {
        Self {
            v0,
            ledger: None,
            phase: crate::Phase::Saddle,
        }
    }

    pub fn with_ledger(v0: f64, ledger: crate::SurfaceLedger) -> Self {
        Self {
            ledger: Some(ledger),
            ..Self::new(v0)
        }
    }

    fn x0(&self) -> f64 {
        5.0 * self.v0.sqrt()
    }

    /// Curvature of the quartic at its minimum. The transverse spring uses it.
    fn spring(&self) -> f64 {
        let x0 = self.x0();
        8.0 * self.v0 / (x0 * x0)
    }

    fn alpha(&self) -> f64 {
        self.x0().recip()
    }

    fn local(&self, x: f64, y: f64) -> (f64, [f64; 2], [f64; 4]) {
        let x0 = self.x0();
        let u = x / x0;
        let u2 = u * u;
        let energy_x = self.v0 * (u2 - 1.0) * (u2 - 1.0);
        let grad_x = 4.0 * self.v0 * u * (u2 - 1.0) / x0;
        let hess_x = 4.0 * self.v0 / (x0 * x0) * (3.0 * u2 - 1.0);
        let alpha = self.alpha();
        let spring = self.spring();
        let along = alpha * x * x;
        let transverse = y - along;
        let dp_dx = -2.0 * alpha * x;
        let energy = energy_x + 0.5 * spring * transverse * transverse;
        let gx = grad_x + spring * transverse * dp_dx;
        let gy = spring * transverse;
        let hxx = hess_x + spring * (dp_dx * dp_dx + transverse * (-2.0 * alpha));
        let hxy = spring * dp_dx;
        let hyy = spring;
        (energy, [gx, gy], [hxx, hxy, hxy, hyy])
    }
}

impl Pes for CoupledWell {
    fn set_phase(&mut self, phase: crate::Phase) {
        self.phase = phase;
    }

    fn enclosed_product(
        &mut self,
        x: &[Interval],
        v: &[Interval],
    ) -> Result<crate::pes::EnclosedProduct, SiError> {
        if x.len() != v.len() || x.is_empty() || x.len() % 2 != 0 {
            return Err(SiError::morse_index(
                crate::error::MorseIndexRefusal::ProductDimension {
                    product: 0,
                    expected: x.len(),
                    actual: v.len(),
                },
            ));
        }
        if !self.v0.is_finite() || self.v0 <= 0.0 {
            return Err(SiError::morse_index(
                crate::error::MorseIndexRefusal::InvalidPotentialScale { value: self.v0 },
            ));
        }
        let point = |value: f64| Interval::new(value, value);
        let v0 = point(self.v0);
        let x0 = point(5.0) * v0.sqrt();
        let alpha = Interval::ONE / x0;
        let spring = point(8.0) * v0 / (x0 * x0);
        let mut value = vec![0.0; x.len()];
        let mut enclosure = Vec::with_capacity(x.len());
        for geometry in 0..x.len() / 2 {
            let offset = 2 * geometry;
            let x_coordinate = x[offset];
            let y_coordinate = x[offset + 1];
            let vx = v[offset];
            let vy = v[offset + 1];
            if !x_coordinate.is_bounded()
                || !y_coordinate.is_bounded()
                || !vx.is_bounded()
                || !vy.is_bounded()
            {
                return Err(SiError::morse_index(
                    crate::error::MorseIndexRefusal::NonFiniteProduct {
                        product: geometry,
                        component: offset,
                    },
                ));
            }
            let u = x_coordinate / x0;
            let u2 = u * u;
            let along = alpha * x_coordinate * x_coordinate;
            let transverse = y_coordinate - along;
            let dp_dx = point(-2.0) * alpha * x_coordinate;
            let hess_x = point(4.0) * v0 / (x0 * x0) * (point(3.0) * u2 - Interval::ONE);
            let hxx = hess_x + spring * (dp_dx * dp_dx + transverse * (point(-2.0) * alpha));
            let hxy = spring * dp_dx;
            let hyy = spring;
            let image_x = hxx * vx + hxy * vy;
            let image_y = hxy * vx + hyy * vy;
            let x_mid = x_coordinate.mid();
            let y_mid = y_coordinate.mid();
            let vx_mid = vx.mid();
            let vy_mid = vy.mid();
            let (_, _, hessian) = self.local(x_mid, y_mid);
            value[offset] = hessian[0] * vx_mid + hessian[1] * vy_mid;
            value[offset + 1] = hessian[2] * vx_mid + hessian[3] * vy_mid;
            enclosure.push(image_x);
            enclosure.push(image_y);
        }
        Ok(crate::pes::EnclosedProduct { value, enclosure })
    }

    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<crate::pes::DirectionalProduct, SiError> {
        if x.len() != v.len() || x.is_empty() || x.len() % 2 != 0 {
            return Err(SiError::value("coupled-well product length"));
        }
        let mut ops = 0u64;
        let bump = |ops: &mut u64, more: u64| -> Result<(), SiError> {
            *ops = ops
                .checked_add(more)
                .ok_or_else(|| SiError::runtime("coupled-well operation count wrapped"))?;
            Ok(())
        };
        let n = x.len() / 2;
        let mut value = vec![0.0; x.len()];
        let mut cubic = vec![0.0; x.len()];
        let mut quartic = vec![0.0; x.len()];
        let mut scale = 0.0_f64;
        let x0 = self.x0();
        let x0_cube = x0 * x0 * x0;
        let x0_fourth = x0_cube * x0;
        let alpha = self.alpha();
        let spring = self.spring();
        for g in 0..n {
            let xg = &x[2 * g..2 * g + 2];
            let vg = &v[2 * g..2 * g + 2];
            let (_energy, _grad, hess) = self.local(xg[0], xg[1]);
            bump(&mut ops, 36)?;
            let hv0 = hess[0] * vg[0] + hess[1] * vg[1];
            bump(&mut ops, 3)?;
            let hv1 = hess[2] * vg[0] + hess[3] * vg[1];
            bump(&mut ops, 3)?;
            value[2 * g] = hv0;
            value[2 * g + 1] = hv1;
            for entry in hess {
                scale = scale.max(entry.abs());
            }
            scale = scale.max(hv0.abs()).max(hv1.abs());
            let u = xg[0] / x0;
            let third = 24.0 * self.v0 * u / x0_cube;
            let fourth = 24.0 * self.v0 / x0_fourth;
            let tx = -2.0 * alpha * xg[0];
            let vx = vg[0];
            let vy = vg[1];
            let dt = tx * vx + vy;
            let dtt = -2.0 * alpha * vx * vx;
            let c0 = third * vx * vx + spring * (dtt * tx + 2.0 * dt * (-2.0 * alpha * vx));
            let c1 = spring * dtt;
            let q0 = fourth * vx * vx * vx + spring * 3.0 * dtt * (-2.0 * alpha * vx);
            cubic[2 * g] = c0;
            cubic[2 * g + 1] = c1;
            quartic[2 * g] = q0;
            bump(&mut ops, 20)?;
            scale = scale.max(c0.abs()).max(c1.abs()).max(q0.abs());
        }
        if let Some(ledger) = &self.ledger {
            ledger.record(self.phase, 3, n);
        }
        Ok(crate::pes::DirectionalProduct {
            value,
            cubic,
            quartic,
            ops,
            scale,
        })
    }

    fn coupled_well_mpfr_v0(&self) -> Result<f64, SiError> {
        Ok(self.v0)
    }

    fn certified_real_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        if orbit.dim != 2
            || orbit.coeff.len() != orbit.k_count * orbit.dim
            || orbit.sigma.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
            || !orbit.theta_star.is_finite()
        {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::CoupledRealOrbit,
            )));
        }
        let add_up = crate::outward::add_up;
        let mul_up = crate::outward::mul_up;
        let mul_down = crate::outward::mul_down;
        let div_up = crate::outward::div_up;
        let mut coordinate = [0.0_f64; 2];
        for k in 0..orbit.k_count {
            for (axis, bound) in coordinate.iter_mut().enumerate() {
                *bound = add_up(*bound, orbit.coeff[k * 2 + axis].abs());
            }
        }
        let x = coordinate[0];
        let y = coordinate[1];
        let sqrt_v0 = crate::outward::sqrt_down(self.v0);
        if sqrt_v0.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::CoupledEnergyScale,
            )));
        }
        let x_squared = mul_up(x, x);
        let v0_denominator = mul_down(125.0, self.v0);
        let root_denominator = mul_down(125.0, sqrt_v0);
        let diagonal = add_up(
            add_up(
                div_up(4.0, 25.0),
                div_up(mul_up(12.0, x_squared), v0_denominator),
            ),
            div_up(mul_up(16.0, y), root_denominator),
        );
        let off_diagonal = div_up(mul_up(16.0, x), root_denominator);
        let bound = add_up(diagonal, off_diagonal).max(add_up(div_up(8.0, 25.0), off_diagonal));
        if bound.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !bound.is_finite() {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::CoupledRealHessianBound,
            )));
        }
        Ok(bound)
    }

    fn certified_bernstein_hessian_bound(
        &mut self,
        orbit: &crate::pes::BernsteinOrbit<'_>,
    ) -> Result<f64, SiError> {
        if orbit.dim != 2
            || orbit.coeff.len() != orbit.k_count * orbit.dim
            || orbit.rho.partial_cmp(&1.0) != Some(std::cmp::Ordering::Greater)
            || orbit.sigma.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
            || !orbit.theta_star.is_finite()
        {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::CoupledBernsteinOrbit,
            )));
        }
        let next_up = f64::next_up;
        let add_up = crate::outward::add_up;
        let sub_up = |a: f64, b: f64| add_up(a, -b);
        let mul_up = crate::outward::mul_up;
        let mul_down = crate::outward::mul_down;
        let div_up = crate::outward::div_up;
        let div_down = crate::outward::div_down;
        let sqrt_up = crate::outward::sqrt_up;
        // On E_rho, |Im theta| <= pi (rho - rho^-1) / 4. Continue the real
        // asinh argument along the vertical segment. Its distance from either
        // branch point is at least 1 - q, where q = (exp(|Im theta|) - 1) / sigma.
        let inverse_rho_low = div_down(1.0, orbit.rho);
        let b = mul_up(0.5, sub_up(orbit.rho, inverse_rho_low));
        let ellipse_height = mul_up(mul_up(0.5, next_up(std::f64::consts::PI)), b);
        let exponential = crate::hvp_cheb::exp_upper(ellipse_height)?;
        let q = div_up(sub_up(exponential, 1.0), orbit.sigma);
        if q.partial_cmp(&1.0) != Some(std::cmp::Ordering::Less) {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::ChirpBranchPoint,
            )));
        }
        // For a, b >= 0 with a + b = 1, concavity of asinh gives
        // asinh(2a/sigma) + asinh(2b/sigma) >= asinh(2/sigma).
        // Also asinh(x) >= x/sqrt(1+x^2), so this algebraic lower bound
        // avoids a platform transcendental.
        let span_denominator = sqrt_up(add_up(mul_up(orbit.sigma, orbit.sigma), 4.0));
        let span = div_down(2.0, span_denominator);
        if span.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::ChirpSpan,
            )));
        }
        let denominator = mul_down(crate::outward::sub_down(1.0, q), span);
        let displacement = div_up(mul_up(2.0, q), denominator);
        let major_axis = add_up(1.0, displacement);
        let root = sqrt_up(sub_up(mul_up(major_axis, major_axis), 1.0));
        let chebyshev_rho = add_up(major_axis, root);
        let mut coordinate = [0.0_f64; 2];
        let mut power = 1.0_f64;
        for k in 0..orbit.k_count {
            for (axis, bound) in coordinate.iter_mut().enumerate() {
                *bound = add_up(*bound, mul_up(orbit.coeff[k * 2 + axis].abs(), power));
            }
            power = mul_up(power, chebyshev_rho);
            if !power.is_finite() {
                return Err(SiError::uncertified(Uncertified::Overflow(
                    CertifiedQuantity::CoupledOrbitMajorant,
                )));
            }
        }
        let x = coordinate[0];
        let y_coord = coordinate[1];
        let sqrt_v0 = crate::outward::sqrt_down(self.v0);
        if sqrt_v0.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::CoupledEnergyScale,
            )));
        }
        let x_squared = mul_up(x, x);
        let v0_denominator = mul_down(125.0, self.v0);
        let root_denominator = mul_down(125.0, sqrt_v0);
        let a = add_up(
            add_up(
                div_up(4.0, 25.0),
                div_up(mul_up(12.0, x_squared), v0_denominator),
            ),
            div_up(mul_up(16.0, y_coord), root_denominator),
        );
        let off = div_up(mul_up(16.0, x), root_denominator);
        let first = add_up(a, off);
        let second = add_up(div_up(8.0, 25.0), off);
        let bound = first.max(second);
        if bound.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !bound.is_finite() {
            return Err(SiError::uncertified(Uncertified::Invalid(
                CertifiedQuantity::CoupledHessianMajorant,
            )));
        }
        Ok(bound)
    }

    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        if n_dof != 2 {
            panic!("CoupledWell has two coordinates");
        }
        let mut energy = vec![0.0; n_geom];
        let mut gradient = vec![0.0; n_geom * n_dof];
        let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
        for g in 0..n_geom {
            let x = xs[g * n_dof];
            let y = xs[g * n_dof + 1];
            let (e, grad, hess) = self.local(x, y);
            energy[g] = e;
            gradient[g * n_dof] = grad[0];
            gradient[g * n_dof + 1] = grad[1];
            hessian[g * n_dof * n_dof..g * n_dof * n_dof + 4].copy_from_slice(&hess);
        }
        if let Some(ledger) = &self.ledger {
            ledger.record(self.phase, deriv.min(2) as usize, n_geom);
        }
        PesDeriv {
            energy,
            gradient: if deriv >= 1 { Some(gradient) } else { None },
            hessian: if deriv >= 2 { Some(hessian) } else { None },
        }
    }
}

/// Proton mass in electron masses. `1.00782503` u is the proton mass.
pub fn coupled_masses() -> Vec<f64> {
    let proton = AMU_IN_ELECTRON_MASSES * 1.00782503;
    vec![proton, proton]
}

/// Full ln kappa of the coupled proton well: orbit, kink prefactor, phase,
/// and the stable saddle mode.
pub struct CoupledLnKappa {
    /// Converged cosine orbit used to evaluate the rate.
    pub orbit: CoupledOrbit,
    pub log_kappa: f64,
    pub bar: f64,
    pub forces: u64,
    pub hvps: u64,
    pub products: u64,
    pub nodes: usize,
    pub d: usize,
    pub action: f64,
    pub log_det: f64,
    pub phase: f64,
    pub log_2sinh: f64,
    /// Newton steps of the coupled orbit. Diagnostics only.
    pub newton: Vec<crate::newton::NewtonIterate>,
}

impl CoupledLnKappa {
    /// The per-iteration Newton record, in the order the steps were taken.
    pub fn newton_history(&self) -> &[crate::newton::NewtonIterate] {
        &self.newton
    }
}

pub struct CoupledSolve {
    pub orbit: CoupledOrbit,
    pub action: f64,
    pub calls: crate::counter::CallCounter,
    /// Newton steps of the coupled orbit. Diagnostics only.
    pub newton: Vec<crate::newton::NewtonIterate>,
}

impl CoupledSolve {
    /// The per-iteration Newton record, in the order the steps were taken.
    pub fn newton_history(&self) -> &[crate::newton::NewtonIterate] {
        &self.newton
    }
}

struct UnindexedCoupledSolve {
    coeff: Vec<f64>,
    k_count: usize,
    masses: Vec<f64>,
    action: f64,
    calls: crate::counter::CallCounter,
    newton: Vec<crate::newton::NewtonIterate>,
}

impl UnindexedCoupledSolve {
    fn with_index(self, negatives: usize) -> CoupledSolve {
        CoupledSolve {
            orbit: CoupledOrbit {
                coeff: self.coeff,
                k_count: self.k_count,
                masses: self.masses,
                index: negatives as i32,
            },
            action: self.action,
            calls: self.calls,
            newton: self.newton,
        }
    }
}

/// Solve the cosines of a coupled orbit and keep as many as its determinant
/// needs.
///
/// The start is cut where the tail of a tanh ends. The solved orbit decays more
/// slowly, and its determinant answers a missing cosine at first order. The
/// action answers at second order and cannot show it. The orbit is therefore
/// judged by its residual in as many further cosines, up to the orbit limit.
/// Where that is above [`orbit::TAIL_RESIDUAL_FRACTION`] of the bar, those
/// cosines take the step of their kinetic term, the ones that matter join the
/// orbit, and it is solved again.
fn solve_coupled_unindexed_with_surface(
    beta: f64,
    well: &CoupledWell,
) -> Result<UnindexedCoupledSolve, SiError> {
    let (mut coeff, mut k_count) = project_coupled(beta, well)?;
    let masses = coupled_masses();
    let d = masses.len();
    let mut pes = well.clone();
    pes.set_phase(crate::Phase::Orbit);
    let mut counter = crate::counter::CallCounter::default();
    let tol = crate::hill::action_tolerance();
    let target = orbit::TAIL_RESIDUAL_FRACTION * tol;
    let mut newton = Vec::new();
    loop {
        // An orbit is judged with at least one cosine more than it has.
        crate::bound::admit_basis(k_count + 1)?;
        let (solved, steps) =
            newton_coupled(&coeff, k_count, beta, &masses, &mut pes, &mut counter, tol)?;
        newton.extend(steps);
        coeff = solved;
        let count = (2 * k_count).min(orbit::COSINE_LIMIT);
        let (mut wide, residual) = orbit::widen(
            &coeff,
            k_count,
            count,
            beta,
            &masses,
            &mut pes,
            &mut counter,
        )?;
        let left_out = &residual[k_count * d..];
        let (_, missing) =
            galerkin::projected_residual(left_out, count - k_count, d, &[], 0, &masses)?;
        if missing <= target {
            break;
        }
        orbit::step_stiff_cosines(&mut wide, &residual, k_count, beta, &masses);
        keep_orbit_parity(&mut wide);
        let enough = orbit::fewest_cosines(&wide, &masses, beta, target);
        eprintln!(
            "orbit profile: residual {missing:.1e} beyond {k_count} cosines, {enough} bring it below {target:.1e}"
        );
        wide.truncate(enough * d);
        (coeff, k_count) = (wide, enough);
    }
    let action = orbit_action(
        &coeff,
        k_count,
        beta,
        &masses,
        &mut pes,
        &mut counter,
        well.v0,
    )?;
    let (_, b_int) =
        crate::spectral::kinetic_integrals(&coeff, k_count, masses.len(), beta, &masses);
    let mut amplitude = 0.0_f64;
    for mode in 0..k_count {
        amplitude = amplitude.max(coeff[mode * masses.len()].abs());
    }
    eprintln!("coupled amplitude {amplitude:.6e} B {b_int:.6e} kept {k_count}");
    Ok(UnindexedCoupledSolve {
        coeff,
        k_count,
        masses,
        action,
        calls: counter,
        newton,
    })
}

pub fn solve_coupled(beta: f64) -> Result<CoupledSolve, SiError> {
    solve_coupled_with_surface(beta, &CoupledWell::new(1.0))
}

fn solve_coupled_with_surface(beta: f64, well: &CoupledWell) -> Result<CoupledSolve, SiError> {
    let mut solved = solve_coupled_unindexed_with_surface(beta, well)?;
    let mut pes = well.clone();
    pes.set_phase(crate::Phase::Orbit);
    let negatives = cosine_index(
        &solved.coeff,
        solved.k_count,
        beta,
        &solved.masses,
        &mut pes,
        &mut solved.calls,
    )?;
    require_coupled_index(negatives)?;
    Ok(solved.with_index(negatives))
}

/// Solve the coupled orbit and require a complete finite-Galerkin index
/// certificate. This explicit path leaves the default rate bit- and
/// count-identical while refusing any unresolved enclosed product.
pub fn solve_coupled_whole_space(beta: f64) -> Result<CoupledSolve, SiError> {
    let well = CoupledWell::new(1.0);
    let solved = solve_coupled_unindexed_with_surface(beta, &well)?;
    certify_coupled_solve(solved, beta, well)
}

fn certify_coupled_solve(
    mut solved: UnindexedCoupledSolve,
    beta: f64,
    mut pes: CoupledWell,
) -> Result<CoupledSolve, SiError> {
    pes.set_phase(crate::Phase::Orbit);
    let inertia = crate::galerkin::certify_cosine_galerkin_index_whole_space(
        &solved.coeff,
        solved.k_count,
        beta,
        &solved.masses,
        &mut pes,
        &mut solved.calls,
    )?;
    require_coupled_index(inertia.negative)?;
    Ok(solved.with_index(inertia.negative))
}

fn solve_coupled_unchecked(beta: f64) -> Result<CoupledSolve, SiError> {
    let solved = solve_coupled_unindexed_with_surface(beta, &CoupledWell::new(1.0))?;
    Ok(solved.with_index(0))
}

/// Orbit at `beta` whose Morse index is certified, using determinant parity
/// when the Ritz bounds stay unresolved.
pub fn solve_coupled_orbit_only(beta: f64) -> Result<CoupledSolve, SiError> {
    let mut solved = solve_coupled_unchecked(beta)?;
    let mut pes = CoupledWell::new(1.0);
    pes.set_phase(crate::Phase::Orbit);
    let index_result = cosine_index(
        &solved.orbit.coeff,
        solved.orbit.k_count,
        beta,
        &solved.orbit.masses,
        &mut pes,
        &mut solved.calls,
    );
    let negatives = match index_result {
        Ok(negative) => negative,
        Err(SiError::Coupled(
            refusal @ crate::error::CoupledRefusal::UnresolvedMorseIndex { .. },
        )) => coupled_gy_index(&solved.orbit, beta, &mut solved.calls, &refusal)?,
        Err(error) => return Err(error),
    };
    finish_coupled_morse_gate(solved, negatives, beta)
}

fn finish_coupled_morse_gate(
    mut solved: CoupledSolve,
    negatives: usize,
    beta: f64,
) -> Result<CoupledSolve, SiError> {
    require_coupled_index(negatives)?;
    eprintln!(
        "coupled orbit: {} cosines, index {negatives}, beta {beta:.6e}",
        solved.orbit.k_count
    );
    solved.orbit.index = negatives as i32;
    Ok(solved)
}

fn coupled_gy_index(
    orbit: &CoupledOrbit,
    beta: f64,
    calls: &mut crate::counter::CallCounter,
    unresolved: &crate::error::CoupledRefusal,
) -> Result<usize, SiError> {
    let gate = evaluate_coupled_gy_index(orbit, beta, unresolved)?;
    calls.hessian = calls.hessian.checked_add(gate.hvps).ok_or_else(|| {
        SiError::prefactor(crate::error::PrefactorRefusal::NumericalFailure {
            stage: "coupled GY Morse-gate total HVP count overflowed",
        })
    })?;
    Ok(gate.negative_modes)
}

struct CoupledGyIndexResult {
    negative_modes: usize,
    /// Rung widths and parities. The Morse-gate test reads them.
    #[cfg(test)]
    parities: Vec<(usize, usize)>,
    hvps: u64,
}

fn evaluate_coupled_gy_index(
    orbit: &CoupledOrbit,
    beta: f64,
    unresolved: &crate::error::CoupledRefusal,
) -> Result<CoupledGyIndexResult, SiError> {
    let mut pes = CoupledWell::new(1.0);
    pes.set_phase(crate::Phase::Hill);
    let context = crate::prefactor_cert::CosineSectorContext::from_cosine_orbit(
        &orbit.coeff,
        orbit.k_count,
        beta,
        &orbit.masses,
        false,
    )?;
    let (omega_max, omega_hvps) = crate::prefactor_cert::estimate_orbit_omega_max(
        &orbit.coeff,
        orbit.k_count,
        beta,
        &orbit.masses,
        context.tau_star,
        &mut pes,
    )?;
    let hill_orbit = crate::hill::HillOrbit {
        coeff: &orbit.coeff,
        k_count: orbit.k_count,
        masses: &orbit.masses,
        beta,
        n_remove: 1,
    };
    let schedule = crate::prefactor_cert::derive_gy_mesh_schedule(
        &hill_orbit,
        omega_max,
        crate::hill::action_tolerance(),
        crate::prefactor_cert::GaussJacobiMeshKind::TurningPointJacobi,
        4,
    )?;
    let problem = context.as_problem(&orbit.coeff, orbit.k_count, omega_max);
    let mut parities = Vec::with_capacity(schedule.rungs.len());
    let mut gate_hvps = omega_hvps;
    for panels in schedule.rungs {
        let rung = crate::prefactor_cert::gy_clustered_sector_prefactor(
            &problem,
            &mut pes,
            panels,
            crate::prefactor_cert::GaussJacobiMeshKind::TurningPointJacobi,
        )?;
        gate_hvps = gate_hvps.checked_add(rung.hvps).ok_or_else(|| {
            SiError::prefactor(crate::error::PrefactorRefusal::NumericalFailure {
                stage: "coupled GY Morse-gate HVP count overflowed",
            })
        })?;
        parities.push((panels, rung.negative_mode_parity));
    }
    let negative_modes = resolve_gy_morse_index(unresolved, &parities)?;
    Ok(CoupledGyIndexResult {
        negative_modes,
        #[cfg(test)]
        parities,
        hvps: gate_hvps,
    })
}

fn resolve_gy_morse_index(
    unresolved: &crate::error::CoupledRefusal,
    parities: &[(usize, usize)],
) -> Result<usize, SiError> {
    let crate::error::CoupledRefusal::UnresolvedMorseIndex {
        certified_negative,
        unresolved: unresolved_count,
        ..
    } = unresolved
    else {
        return Err(SiError::prefactor(
            crate::error::PrefactorRefusal::InvalidInput {
                detail: "GY Morse resolution requires unresolved Ritz bounds",
            },
        ));
    };
    let Some(&(_first_panels, first_parity)) = parities.first() else {
        return Err(SiError::prefactor(
            crate::error::PrefactorRefusal::InsufficientMeshes {
                found: 0,
                required: 1,
            },
        ));
    };
    if first_parity > 1 {
        return Err(SiError::prefactor(
            crate::error::PrefactorRefusal::InvalidInput {
                detail: "GY Morse parity must be zero or one",
            },
        ));
    }
    for &(panels, parity) in &parities[1..] {
        if parity != first_parity {
            return Err(SiError::prefactor(
                crate::error::PrefactorRefusal::LostNegativeMode {
                    rung: panels,
                    nodes: panels,
                    expected: first_parity,
                    found: parity,
                },
            ));
        }
    }

    let bounds = crate::prefactor_cert::MorseCountBounds {
        certified_negative: *certified_negative,
        unresolved: *unresolved_count,
    };
    crate::prefactor_cert::unique_morse_count_from_parity(bounds, first_parity)?
        .ok_or_else(|| SiError::coupled(unresolved.clone()))
}

fn require_coupled_index(negatives: usize) -> Result<(), SiError> {
    if negatives != 1 {
        return Err(SiError::index(1, negatives));
    }
    Ok(())
}

/// Index-one orbit at `beta` from the separated-kink cosine series.
pub fn solved_coupled_orbit(beta: f64) -> Result<CoupledOrbit, SiError> {
    Ok(solve_coupled(beta)?.orbit)
}

/// Logarithm of the instanton rate over saddle QTST, at proton mass.
///
/// `action` integrates `(V − V‡)` plus the kinetic term, so `−action`
/// contains `β V‡`. `log_2sinh` is only the transverse stable mode.
/// This is not the tunnel splitting. The splitting is `exp(−S)` with the
/// positive kink action. The value is dimensionless, with `ℏ = 1`.
pub fn coupled_ln_kappa(beta: f64) -> Result<CoupledLnKappa, SiError> {
    coupled_ln_kappa_with_surface(beta, &mut CoupledWell::new(1.0))
}

pub fn coupled_ln_kappa_with_surface(
    beta: f64,
    pes: &mut CoupledWell,
) -> Result<CoupledLnKappa, SiError> {
    coupled_ln_kappa_with_orbit(beta, pes, |_| Ok(()))
}

/// Observe the computed orbit even when the rate fails its certification bound.
pub fn coupled_ln_kappa_with_orbit(
    beta: f64,
    pes: &mut CoupledWell,
    observe: impl FnOnce(&CoupledOrbit) -> Result<(), SiError>,
) -> Result<CoupledLnKappa, SiError> {
    let rate = coupled_candidate_with_surface(beta, pes)?;
    observe(&rate.orbit)?;
    require_rate_bar(rate)
}

/// Coupled rate with the complete finite-Galerkin index gate enabled.
///
/// Surfaces without rigorous enclosed products return a typed refusal.
pub fn coupled_ln_kappa_whole_space(beta: f64) -> Result<CoupledLnKappa, SiError> {
    let rate = coupled_rate_candidate_whole_space(beta)?;
    require_rate_bar(rate)
}

fn coupled_rate_candidate_whole_space(beta: f64) -> Result<CoupledLnKappa, SiError> {
    let solved = solve_coupled_whole_space(beta)?;
    let mut pes = CoupledWell::new(1.0);
    pes.set_phase(crate::Phase::Hill);
    finish_coupled_rate(solved, beta, &mut pes)
}

fn require_rate_bar(rate: CoupledLnKappa) -> Result<CoupledLnKappa, SiError> {
    let required = crate::hill::LN_KAPPA_CERTIFICATION_BAR;
    if !rate.bar.is_finite() || rate.bar > required {
        return Err(SiError::coupled(
            crate::error::CoupledRefusal::UncertifiedRateBar {
                bar: rate.bar,
                required,
            },
        ));
    }
    Ok(rate)
}

#[cfg(test)]
pub(crate) fn coupled_rate_candidate(beta: f64) -> Result<CoupledLnKappa, SiError> {
    coupled_candidate_with_surface(beta, &mut CoupledWell::new(1.0))
}

fn coupled_candidate_with_surface(
    beta: f64,
    pes: &mut CoupledWell,
) -> Result<CoupledLnKappa, SiError> {
    let solved = solve_coupled_with_surface(beta, pes)?;
    pes.set_phase(crate::Phase::Hill);
    finish_coupled_rate(solved, beta, pes)
}

fn finish_coupled_rate(
    solved: CoupledSolve,
    beta: f64,
    pes: &mut CoupledWell,
) -> Result<CoupledLnKappa, SiError> {
    let produced = crate::kink_nufft::production_prefactor(
        &solved.orbit.coeff,
        solved.orbit.k_count,
        beta,
        &solved.orbit.masses,
        pes,
        1,
    )?;
    let (_, b_int) = crate::spectral::kinetic_integrals(
        &solved.orbit.coeff,
        solved.orbit.k_count,
        solved.orbit.masses.len(),
        beta,
        &solved.orbit.masses,
    );
    let phase = crate::spectral::thermal_phase(b_int)?;
    let mass = match solved.orbit.masses.first() {
        Some(mass) => *mass,
        None => return Err(SiError::runtime("the coupled well has no mass")),
    };
    let omega = (pes.spring() / mass).sqrt();
    let log_2sinh = crate::spectral::log_two_sinh(0.5 * beta * omega)?;
    let log_kappa = produced.log_det + phase + log_2sinh - solved.action;
    if !log_kappa.is_finite() {
        return Err(SiError::runtime("coupled ln kappa was not finite"));
    }
    let bar = produced.bar + crate::hill::action_tolerance();
    let hvps = solved
        .calls
        .hessian
        .checked_add(produced.products)
        .ok_or_else(|| SiError::runtime("coupled HVP count overflowed"))?;
    Ok(CoupledLnKappa {
        log_kappa,
        bar,
        forces: solved.calls.gradient,
        hvps,
        products: produced.products,
        nodes: produced.nodes,
        d: solved.orbit.masses.len(),
        orbit: solved.orbit,
        action: solved.action,
        log_det: produced.log_det,
        phase,
        log_2sinh,
        newton: solved.newton,
    })
}

/// Ritz values sampled from the cosine action Hessian.
///
/// This single-seed Lanczos traversal is not a whole-space inertia
/// certificate. It remains the default solely to preserve the established
/// rate path; callers requiring a certificate use the explicit whole-space
/// rate entry point.
fn cosine_index(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut CoupledWell,
    counter: &mut crate::counter::CallCounter,
) -> Result<usize, SiError> {
    let d = masses.len();
    let n = k_count * d;
    if k_count < 2 {
        return Err(SiError::value("coupled index"));
    }
    let jacobian = NodalJacobian::measure(coeff, k_count, beta, masses, pes, counter)?;
    let mut v = crate::galerkin::cosine_index_seed(coeff, k_count, d)?;
    let mut v_prev = vec![0.0; n];
    let mut beta_prev = 0.0;
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut alpha = Vec::new();
    let mut beta_off = Vec::new();
    loop {
        let mut w = jacobian.product(&v)?;
        let diag = dot_local(&v, &w);
        for i in 0..n {
            w[i] -= diag * v[i] + beta_prev * v_prev[i];
        }
        crate::galerkin::reorthogonalize(&mut w, &basis, &v)?;
        alpha.push(diag);
        basis.push(v.clone());
        let exit = norm_local(&w);
        let scale = alpha
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let roundoff = (basis.len() * n) as f64 * f64::EPSILON * scale;
        let invariant = !(exit > roundoff) || basis.len() == n;
        let resolution = lowest_modes(&alpha, &beta_off, exit, roundoff, invariant, n)?;
        if let Some(count) = resolve_lowest_modes(resolution, invariant)? {
            return Ok(count);
        }
        beta_off.push(exit);
        v_prev = v;
        v = w.iter().map(|component| component / exit).collect();
        beta_prev = exit;
    }
}

#[derive(Debug, PartialEq)]
struct RitzTally {
    certified_negative: usize,
    certified_positive: usize,
    unresolved: usize,
    lowest_ritz: f64,
    lowest_radius: f64,
    residual: f64,
    roundoff: f64,
    krylov_rank: usize,
    dimension: usize,
    operator_scale: f64,
}

#[derive(Debug, PartialEq)]
enum LowestModes {
    Certified(usize),
    Unresolved(RitzTally),
    Pending(RitzTally),
}

fn unresolved_index(tally: RitzTally) -> SiError {
    SiError::coupled(crate::error::CoupledRefusal::UnresolvedMorseIndex {
        certified_negative: tally.certified_negative,
        certified_positive: tally.certified_positive,
        unresolved: tally.unresolved,
        lowest_ritz: tally.lowest_ritz,
        lowest_radius: tally.lowest_radius,
        residual: tally.residual,
        roundoff: tally.roundoff,
        krylov_rank: tally.krylov_rank,
        dimension: tally.dimension,
        operator_scale: tally.operator_scale,
    })
}

fn resolve_lowest_modes(
    resolution: LowestModes,
    invariant: bool,
) -> Result<Option<usize>, SiError> {
    match resolution {
        LowestModes::Certified(count) => Ok(Some(count)),
        LowestModes::Unresolved(tally) => Err(unresolved_index(tally)),
        LowestModes::Pending(tally) if invariant => Err(unresolved_index(tally)),
        LowestModes::Pending(_) => Ok(None),
    }
}

fn lowest_modes(
    alpha: &[f64],
    beta_off: &[f64],
    exit: f64,
    roundoff: f64,
    invariant: bool,
    dimension: usize,
) -> Result<LowestModes, SiError> {
    let built = alpha.len();
    if built == 0 || beta_off.len() + 1 != built {
        return Err(SiError::runtime("the action Lanczos basis is inconsistent"));
    }
    let mut tri = vec![0.0; built * built];
    for j in 0..built {
        tri[j * built + j] = alpha[j];
        if j + 1 < built {
            tri[j * built + j + 1] = beta_off[j];
            tri[(j + 1) * built + j] = beta_off[j];
        }
    }
    let (evals, vecs) = crate::linalg::eigh(&tri, built)?;
    let mut modes = Vec::with_capacity(built);
    for (column, theta) in evals.iter().enumerate() {
        let last = vecs[(built - 1) * built + column].abs();
        let residual = exit * last;
        modes.push((*theta, residual, residual + roundoff));
    }
    modes.sort_by(|left, right| left.0.total_cmp(&right.0));
    let (lowest, lowest_residual, lowest_radius) = modes[0];
    let certified_negative = modes
        .iter()
        .filter(|(theta, _, radius)| theta + radius < 0.0)
        .count();
    let certified_positive = modes
        .iter()
        .filter(|(theta, _, radius)| theta - radius > 0.0)
        .count();
    let unresolved = modes.len() - certified_negative - certified_positive;
    let operator_scale = roundoff / ((built * dimension) as f64 * f64::EPSILON);
    let tally = RitzTally {
        certified_negative,
        certified_positive,
        unresolved,
        lowest_ritz: lowest,
        lowest_radius,
        residual: lowest_residual,
        roundoff,
        krylov_rank: built,
        dimension,
        operator_scale,
    };
    if certified_negative >= 2 {
        return Ok(LowestModes::Certified(certified_negative));
    }
    if modes.len() > 1 {
        let (second, _, second_radius) = modes[1];
        if lowest + lowest_radius < 0.0 && second - second_radius > 0.0 {
            return Ok(LowestModes::Certified(certified_negative));
        }
        if lowest - lowest_radius <= 0.0
            && lowest + lowest_radius >= 0.0
            && second - second_radius > 0.0
            && lowest_residual <= roundoff
        {
            return Ok(LowestModes::Unresolved(tally));
        }
    }
    if invariant && unresolved == 0 {
        return Ok(LowestModes::Certified(certified_negative));
    }
    Ok(LowestModes::Pending(tally))
}

fn dot_local(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm_local(a: &[f64]) -> f64 {
    dot_local(a, a).sqrt()
}

fn orbit_action(
    coeff: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut CoupledWell,
    counter: &mut crate::counter::CallCounter,
    e_ts: f64,
) -> Result<f64, SiError> {
    let m = crate::galerkin::dealias_m(k_count);
    let (kinetic, _) =
        crate::spectral::kinetic_integrals(coeff, k_count, masses.len(), beta, masses);
    Ok(crate::galerkin::potential_integral(coeff, k_count, beta, pes, counter, e_ts, m)? + kinetic)
}

/// Cosines whose kinetic diagonal does not exceed the reactant curvature.
///
/// Stiffer modes are already handled by the diagonal. The rest feel the kink.
fn soft_cosine_count(
    k_count: usize,
    omega: f64,
    beta: f64,
    masses: &[f64],
    reactant: f64,
) -> usize {
    let mut count = 1usize;
    for k in 1..k_count {
        let kinetic = (omega * k as f64).powi(2) * (beta / 2.0);
        let mut softer = false;
        for &mass in masses {
            if mass * kinetic <= reactant * (beta / 2.0) {
                softer = true;
            }
        }
        if !softer {
            break;
        }
        count = k + 1;
    }
    count.min(k_count)
}

fn coarse_scale(block: &[f64], n_c: usize) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let (values, vectors) = crate::linalg::eigh(block, n_c)?;
    let scale = values
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let rounding = (n_c as f64) * f64::EPSILON * scale;
    let mut inv_sqrt = vec![1.0; n_c];
    for (slot, value) in inv_sqrt.iter_mut().zip(&values) {
        if value.abs() > rounding {
            *slot = value.abs().sqrt().recip();
        }
    }
    Ok((vectors, inv_sqrt))
}

fn apply_block_scale(
    z: &[f64],
    stiff: &[f64],
    vectors: &[f64],
    inv_sqrt: &[f64],
    n_c: usize,
) -> Vec<f64> {
    let n = z.len();
    let mut out = vec![0.0; n];
    let mut coeff = vec![0.0; n_c];
    for j in 0..n_c {
        let mut sum = 0.0;
        for i in 0..n_c {
            sum += vectors[i * n_c + j] * z[i];
        }
        coeff[j] = sum * inv_sqrt[j];
    }
    for i in 0..n_c {
        let mut sum = 0.0;
        for j in 0..n_c {
            sum += vectors[i * n_c + j] * coeff[j];
        }
        out[i] = sum;
    }
    for i in n_c..n {
        out[i] = z[i] / stiff[i].sqrt();
    }
    out
}

/// Drop the coefficients that the symmetry of the well forbids.
///
/// The well is even in `x`. Half a period on, the orbit therefore has `x`
/// reversed and `y` unchanged, so `x` holds odd cosines only and `y` even ones.
/// The two kinks approach each other against a curvature that vanishes as
/// `exp(-ωβ/2)`, and that motion has the opposite parity. Left in, it turns the
/// rounding of a linear solve into a step of any length.
fn keep_orbit_parity(coeff: &mut [f64]) {
    for (mode, pair) in coeff.chunks_exact_mut(2).enumerate() {
        pair[mode % 2] = 0.0;
    }
}

/// The cosine equations of the coupled well as [`chord_newton`] sees them.
///
/// A Jacobian is the Hessian at every node, measured again for each step.
/// MINRES applies it without the surface.
struct CoupledNewton<'a> {
    k_count: usize,
    beta: f64,
    masses: &'a [f64],
    tol: f64,
    /// Free-particle diagonal, the preconditioner of the stiff cosines.
    stiff: Vec<f64>,
    /// Cosines whose preconditioner is a block of the Jacobian.
    k_coarse: usize,
    pes: &'a mut CoupledWell,
    counter: &'a mut crate::counter::CallCounter,
    linear: KrylovTrace,
    krylov: usize,
    iterates: Vec<crate::newton::NewtonIterate>,
}

/// A Jacobian and the inverse square root of its block of soft cosines.
struct CoupledFactor<'a> {
    jacobian: NodalJacobian<'a>,
    coarse: Option<(Vec<f64>, Vec<f64>)>,
}

impl<'a> ChordProblem for CoupledNewton<'a> {
    /// The residual and its mass-weighted largest entry.
    type Evaluation = (Vec<f64>, f64);
    type Factor = CoupledFactor<'a>;
    type Error = SiError;

    fn evaluate(&mut self, x: &[f64]) -> Result<Self::Evaluation, SiError> {
        let m = galerkin::dealias_m(self.k_count);
        let (k_count, masses) = (self.k_count, self.masses);
        let at = galerkin::galerkin_cc(
            x,
            k_count,
            self.beta,
            masses,
            self.pes,
            self.counter,
            false,
            m,
        )?;
        let (mut residual, largest) =
            galerkin::projected_residual(&at.residual, k_count, masses.len(), &[], 0, masses)?;
        keep_orbit_parity(&mut residual);
        Ok((residual, largest))
    }

    fn residual_norm(&self, at: &Self::Evaluation) -> f64 {
        at.1
    }

    fn factor(
        &mut self,
        x: &[f64],
        _: &Self::Evaluation,
        _: usize,
    ) -> Result<Option<(Self::Factor, JacobianSource)>, SiError> {
        let (k_count, k_coarse) = (self.k_count, self.k_coarse);
        let jacobian =
            NodalJacobian::measure(x, k_count, self.beta, self.masses, self.pes, self.counter)?;
        let coarse = if (2..k_count).contains(&k_coarse) {
            let block = jacobian.leading_block(k_coarse)?;
            Some(coarse_scale(&block, k_coarse * self.masses.len())?)
        } else {
            None
        };
        let factor = CoupledFactor { jacobian, coarse };
        Ok(Some((factor, JacobianSource::Measured)))
    }

    fn correction(
        &mut self,
        factor: &Self::Factor,
        _: &[f64],
        at: &Self::Evaluation,
    ) -> Result<Vec<f64>, SiError> {
        let rhs: Vec<f64> = at.0.iter().map(|value| -value).collect();
        let n_c = self.k_coarse * self.masses.len();
        let stiff = &self.stiff;
        let run = galerkin::minres_open_scaled_traced(
            |direction| factor.jacobian.product(direction),
            &rhs,
            self.tol,
            |z| {
                let mut scaled = match &factor.coarse {
                    Some((vectors, inv_sqrt)) => {
                        apply_block_scale(z, stiff, vectors, inv_sqrt, n_c)
                    }
                    None => z
                        .iter()
                        .zip(stiff)
                        .map(|(value, pivot)| value / pivot.sqrt())
                        .collect(),
                };
                keep_orbit_parity(&mut scaled);
                Ok(scaled)
            },
        )?;
        self.linear = run.trace;
        self.krylov += run.trace.iterations;
        match run.outcome {
            MinresOutcome::ZeroRhs(step)
            | MinresOutcome::Converged(step)
            | MinresOutcome::Breakdown { x: step, .. }
            | MinresOutcome::Exhausted { x: step, .. } => Ok(step),
            MinresOutcome::OnTrustBoundary(_) => Err(SiError::runtime(
                "preconditioned MINRES stopped on a trust boundary",
            )),
        }
    }

    fn admissible(&mut self, x: &[f64], trial: &[f64]) -> bool {
        galerkin::keeps_its_kinetic_integral(x, trial, self.k_count, self.beta, self.masses)
    }

    fn observe(&mut self, step: &ChordStep, correction: &[f64]) -> Result<(), SiError> {
        let (step_norm, state_step_norm, weighted_step_norm) =
            galerkin::coefficient_step_norms(correction, self.masses, step.damping)?;
        let trace = self.linear;
        self.iterates.push(crate::newton::NewtonIterate {
            iteration: step.iteration,
            residual_norm: step.after,
            step_norm,
            step_metric: crate::newton::StepMetric::CoefficientInfinity,
            krylov_iterations: trace.iterations,
            relative_residual: trace.relative(),
            linear_residual: if trace.estimated {
                crate::newton::LinearResidual::MinresEstimate
            } else {
                crate::newton::LinearResidual::True
            },
            line_search: Some(step.damping),
            trust_radius: None,
            accepted: step.accepted,
            tolerance: self.tol,
            state_step_norm,
            weighted_step_norm,
            krylov_solver: Some(crate::newton::KrylovSolver::Minres),
            krylov_final_relative_residual: trace.relative_checked(),
        });
        Ok(())
    }
}

/// Newton on the cosines of the coupled well.
///
/// `tol` is the residual bar of the orbit. It settles the action, which is
/// stationary there. The determinant is read on the same orbit, so the steps go
/// on to [`DETERMINANT_RESIDUAL_FRACTION`] of the bar, or to the residual that
/// rounding allows.
///
/// The well is a closed form whose Hessian costs a node what its gradient
/// costs, so the price of a step is its linear solve. Each step therefore
/// measures its own Jacobian, which needs the fewest of them.
///
/// The constant mode has no kinetic term, so its preconditioner takes the
/// first Matsubara stiffness. That keeps the preconditioner positive.
fn newton_coupled(
    coeff_in: &[f64],
    k_count: usize,
    beta: f64,
    masses: &[f64],
    pes: &mut CoupledWell,
    counter: &mut crate::counter::CallCounter,
    tol: f64,
) -> Result<(Vec<f64>, Vec<crate::newton::NewtonIterate>), SiError> {
    let d = masses.len();
    let omega = 2.0 * PI / beta;
    let reactant = pes.spring();
    let mut stiff = vec![0.0; k_count * d];
    for mode in 0..k_count {
        let harmonic = if mode == 0 { 1.0 } else { mode as f64 };
        let kinetic = (omega * harmonic).powi(2) * (beta / 2.0);
        // Constant mode averages cos^0 = 1. A higher cosine averages 1/2.
        let potential = if mode == 0 { beta } else { beta / 2.0 };
        for a in 0..d {
            stiff[mode * d + a] = masses[a] * kinetic + potential * reactant;
        }
    }
    let k_coarse = soft_cosine_count(k_count, omega, beta, masses, reactant);
    let before = *counter;
    let mut problem = CoupledNewton {
        k_count,
        beta,
        masses,
        tol,
        stiff,
        k_coarse,
        pes,
        counter,
        linear: KrylovTrace::exact_zero(),
        krylov: 0,
        iterates: Vec::new(),
    };
    let options = ChordOptions::default()
        .with_tolerance(DETERMINANT_RESIDUAL_FRACTION * tol)
        .with_floor(Some(tol))
        .with_max_steps(galerkin::ORBIT_STEPS)
        .with_refresh_above(Some(f64::MIN_POSITIVE));
    let solved = chord_newton(&mut problem, coeff_in.to_vec(), None, &options)
        .map_err(|error| galerkin::chord_refusal(error, k_count))?;
    eprintln!(
        "orbit profile: {} steps on {} Jacobians, krylov {} coarse {k_coarse} cosines {k_count} residual {:.1e} forces {} hvps {}",
        solved.steps,
        solved.factorizations,
        problem.krylov,
        solved.measure,
        problem.counter.gradient - before.gradient,
        problem.counter.hessian - before.hessian,
    );
    Ok((solved.x, problem.iterates))
}

fn project_coupled(beta: f64, well: &CoupledWell) -> Result<(Vec<f64>, usize), SiError> {
    let omega = well.spring().sqrt() / coupled_masses()[0].sqrt();
    let gamma = omega * beta / (4.0 * PI);
    if !(gamma > 0.0) {
        return Err(SiError::runtime("the coupled kink width vanished"));
    }
    eprintln!("coupled profile gamma {gamma:.6e}");
    let mut panels = 8usize;
    let mut previous: Option<Vec<f64>> = None;
    let mut previous_diff: Option<f64> = None;
    loop {
        let coeff = sample_coupled(well, gamma, panels);
        if let Some(before) = &previous {
            let keep = before.len().min(coeff.len());
            let mut diff = 0.0_f64;
            for k in 0..keep {
                diff = diff.max((before[k] - coeff[k]).abs());
            }
            let scale = coeff.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let bar = (panels * keep) as f64 * f64::EPSILON * scale;
            if diff <= bar {
                let trimmed = trim_coupled(&coeff);
                let k_count = trimmed.len() / 2;
                if k_count < 2 {
                    return Err(SiError::runtime("the coupled profile lost its kink"));
                }
                let mut responded = transverse_response(&trimmed, beta, well, coupled_masses()[0])?;
                keep_orbit_parity(&mut responded);
                let trimmed = trim_coupled(&responded);
                let k_count = trimmed.len() / 2;
                if k_count < 2 {
                    return Err(SiError::runtime("the coupled profile lost its kink"));
                }
                eprintln!("coupled projection {k_count} cosines");
                return Ok((trimmed, k_count));
            }
            if let Some(earlier) = previous_diff {
                if diff >= earlier {
                    return Err(SiError::runtime(
                        "the coupled profile did not settle in the cosine basis",
                    ));
                }
            }
            previous_diff = Some(diff);
        }
        previous = Some(coeff);
        panels = panels
            .checked_mul(2)
            .ok_or_else(|| SiError::runtime("coupled profile grid overflowed"))?;
    }
}

fn sample_coupled(well: &CoupledWell, gamma: f64, panels: usize) -> Vec<f64> {
    let modes = panels / 2;
    let mut coeff = vec![0.0; modes * 2];
    let x0 = well.x0();
    let alpha = well.alpha();
    for j in 0..panels {
        let turns = 2.0 * j as f64 / panels as f64;
        let x = x0 * tanh_certified(gamma * cospi_certified(turns));
        let y = alpha * x * x;
        harmonics::for_each_cosine(turns, modes, |k, weight| {
            coeff[k * 2] += x * weight;
            coeff[k * 2 + 1] += y * weight;
        });
    }
    let inv = 1.0 / panels as f64;
    for a in 0..2 {
        coeff[a] *= inv;
    }
    let two = inv + inv;
    for k in 1..modes {
        for a in 0..2 {
            coeff[k * 2 + a] *= two;
        }
    }
    coeff
}

/// `y` that satisfies `m y'' = κ (y − α x²)` for the projected `x`.
fn transverse_response(
    coeff: &[f64],
    beta: f64,
    well: &CoupledWell,
    mass_y: f64,
) -> Result<Vec<f64>, SiError> {
    let modes = coeff.len() / 2;
    let panels = modes
        .checked_mul(4)
        .ok_or_else(|| SiError::runtime("the transverse response grid overflowed"))?;
    let mut square = vec![0.0; modes];
    let mut row = vec![0.0; modes];
    for j in 0..panels {
        let mut x = 0.0;
        harmonics::for_each_cosine(2.0 * j as f64 / panels as f64, modes, |k, cosine| {
            row[k] = cosine;
            x += coeff[k * 2] * cosine;
        });
        crate::linalg::add_scaled(&mut square, x * x, &row);
    }
    let inv = 1.0 / panels as f64;
    square[0] *= inv;
    let two = inv + inv;
    for slot in square.iter_mut().skip(1) {
        *slot *= two;
    }
    let spring = well.spring();
    let alpha = well.alpha();
    let omega = 2.0 * PI / beta;
    let mut out = coeff.to_vec();
    for k in 0..modes {
        let kinetic = if k == 0 {
            0.0
        } else {
            mass_y * (omega * k as f64).powi(2)
        };
        let denom = spring + kinetic;
        out[k * 2 + 1] = spring * alpha * square[k] / denom;
    }
    Ok(out)
}

fn trim_coupled(coeff: &[f64]) -> Vec<f64> {
    let modes = coeff.len() / 2;
    let scale = coeff.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let roundoff = (coeff.len() as f64) * f64::EPSILON * scale;
    let mut discarded = 0.0_f64;
    let mut keep = modes;
    for k in (2..modes).rev() {
        let next = discarded + coeff[k * 2].abs() + coeff[k * 2 + 1].abs();
        if next > roundoff {
            break;
        }
        discarded = next;
        keep = k;
    }
    coeff[..keep * 2].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{CoupledRefusal, MorseIndexRefusal};

    #[test]
    fn coupled_enclosed_product_encloses_constants_and_refuses_invalid_scales(
    ) -> Result<(), SiError> {
        let point = |value: f64| Interval::new(value, value);
        let mut well = CoupledWell::new(1.0);
        let image = well.enclosed_product(
            &[point(1.0), Interval::ZERO],
            &[Interval::ZERO, Interval::ONE],
        )?;
        let exact_spring = point(8.0) / point(25.0);
        let enclosed_spring = image.enclosure[1];
        if enclosed_spring.inf() > exact_spring.inf() || enclosed_spring.sup() < exact_spring.sup()
        {
            return Err(SiError::runtime(
                "coupled product did not enclose the exact transverse spring",
            ));
        }
        let exact_mixed = -(point(16.0) / point(125.0));
        let enclosed_mixed = image.enclosure[0];
        if enclosed_mixed.inf() > exact_mixed.inf() || enclosed_mixed.sup() < exact_mixed.sup() {
            return Err(SiError::runtime(
                "coupled product did not enclose the exact mixed curvature",
            ));
        }

        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut invalid_well = CoupledWell::new(invalid);
            match invalid_well.enclosed_product(
                &[Interval::ZERO, Interval::ZERO],
                &[Interval::ONE, Interval::ZERO],
            ) {
                Err(SiError::MorseIndex(MorseIndexRefusal::InvalidPotentialScale { value }))
                    if (value.is_nan() && invalid.is_nan())
                        || value.to_bits() == invalid.to_bits() => {}
                Err(error) => return Err(error),
                Ok(_) => {
                    return Err(SiError::runtime(
                        "invalid coupled-well scale produced an enclosed product",
                    ))
                }
            }
        }
        Ok(())
    }

    #[test]
    fn coupled_saddle_has_a_certified_finite_space_index() -> Result<(), SiError> {
        let mut pes = CoupledWell::new(1.0);
        let masses = coupled_masses();
        let mut counter = crate::counter::CallCounter::default();
        let certificate = crate::galerkin::certify_cosine_galerkin_index_whole_space(
            &[0.0, 0.0, 0.0, 0.0],
            2,
            500.0,
            &masses,
            &mut pes,
            &mut counter,
        )?;
        assert_eq!(certificate.negative, 1);
        assert_eq!(
            counter.hessian,
            (masses.len() * (crate::galerkin::dealias_m(2) + 1)) as u64
        );
        Ok(())
    }

    #[test]
    fn whole_space_gate_certifies_a_real_coupled_orbit() -> Result<(), SiError> {
        let temperature = crate::spectral::pre_codata_kelvin(150.0);
        let beta = 1.0 / (crate::spectral::KB_DEFAULT * temperature);
        let well = CoupledWell::new(1.0);
        let unindexed = solve_coupled_unindexed_with_surface(beta, &well)?;
        let before = unindexed.calls.hessian;
        let expected_certificate_calls = unindexed
            .masses
            .len()
            .checked_mul(crate::galerkin::dealias_m(unindexed.k_count) + 1)
            .ok_or_else(|| SiError::runtime("certificate call count overflowed"))?;
        let solved = certify_coupled_solve(unindexed, beta, well)?;
        assert_eq!(solved.orbit.index, 1);
        assert_eq!(
            solved.calls.hessian,
            before + expected_certificate_calls as u64
        );
        Ok(())
    }

    #[test]
    fn whole_space_rate_path_reaches_its_typed_bar_gate() -> Result<(), SiError> {
        let temperature = crate::spectral::pre_codata_kelvin(150.0);
        let beta = 1.0 / (crate::spectral::KB_DEFAULT * temperature);
        match coupled_ln_kappa_whole_space(beta) {
            Err(SiError::Coupled(CoupledRefusal::UncertifiedRateBar { bar, required }))
                if bar.is_finite() && bar > required =>
            {
                Ok(())
            }
            Err(error) => Err(error),
            Ok(_) => Err(SiError::runtime(
                "the whole-space rate unexpectedly met the rate bar",
            )),
        }
    }

    #[test]
    fn whole_space_rate_candidates_report_their_costs() -> Result<(), SiError> {
        for temperature in [150.0, 100.0, 50.0] {
            let kelvin = crate::spectral::pre_codata_kelvin(temperature);
            let beta = 1.0 / (crate::spectral::KB_DEFAULT * kelvin);
            let rate = coupled_rate_candidate_whole_space(beta)?;
            println!(
                "whole_space temperature={temperature} ln_kappa_bits={:016x} forces={} hvps={} products={}",
                rate.log_kappa.to_bits(),
                rate.forces,
                rate.hvps,
                rate.products,
            );
        }
        Ok(())
    }

    #[test]
    fn action_ritz_intervals_separate_zero_two_and_unresolved_counts() {
        let zero =
            lowest_modes(&[1.0, 2.0], &[0.0], 0.0, 0.0, true, 2).expect("index-zero Ritz values");
        assert_eq!(
            resolve_lowest_modes(zero, true).expect("resolved zero"),
            Some(0)
        );

        let two =
            lowest_modes(&[-2.0, -1.0], &[0.0], 0.0, 0.0, false, 2).expect("index-two Ritz values");
        assert_eq!(
            resolve_lowest_modes(two, false).expect("resolved two"),
            Some(2)
        );

        let unresolved =
            lowest_modes(&[-1.0, 0.0], &[0.0], 0.0, 0.0, true, 2).expect("unresolved Ritz values");
        assert!(matches!(
            resolve_lowest_modes(unresolved, true),
            Err(SiError::Coupled(CoupledRefusal::UnresolvedMorseIndex {
                certified_negative: 1,
                certified_positive: 0,
                unresolved: 1,
                ..
            }))
        ));

        let summed_radius =
            lowest_modes(&[-0.5], &[], 0.2, 0.4, false, 1).expect("nonzero residual and roundoff");
        match summed_radius {
            LowestModes::Pending(tally) => {
                assert_eq!(tally.certified_negative, 0);
                assert_eq!(tally.certified_positive, 0);
                assert_eq!(tally.unresolved, 1);
                assert_eq!(tally.residual.to_bits(), 0.2_f64.to_bits());
                assert_eq!(tally.lowest_radius.to_bits(), (0.2_f64 + 0.4).to_bits());
            }
            other => panic!("summed radius did not leave the Ritz value unresolved: {other:?}"),
        }
    }

    /// The coupled-well Newton reports MINRES solves, equal masses make the
    /// weighted step the state step times `sqrt(m)`, and the orbit it returns
    /// meets the action tolerance by an independent direct-sum residual.
    #[test]
    fn coupled_newton_history_matches_independent_values() {
        use crate::newton::{KrylovSolver, NewtonHistory};
        let beta = 1.0 / (crate::spectral::KB_DEFAULT * crate::spectral::pre_codata_kelvin(150.0));
        let solved = solve_coupled(beta).expect("coupled orbit");
        let history = solved.newton_history();
        assert!(!history.is_empty());
        let mass = coupled_masses()[0];
        let tol = crate::hill::action_tolerance();
        assert_eq!(history[0].iteration, 0);
        for record in history {
            assert_eq!(record.krylov_solver, Some(KrylovSolver::Minres));
            assert_eq!(record.gmres_final_relative_residual(), None);
            let relative = record
                .krylov_final_relative_residual
                .expect("a Krylov solve ran");
            assert!(relative.is_finite() && relative >= 0.0);
            assert_eq!(relative, record.relative_residual);
            assert!(record.state_step_norm >= record.step_norm);
            let gap = (record.weighted_step_norm - mass.sqrt() * record.state_step_norm).abs();
            assert!(
                gap <= 8.0 * f64::EPSILON * record.weighted_step_norm,
                "{gap}"
            );
            assert_eq!(record.tolerance, tol);
        }
        let last = history.last().expect("a step was taken");
        assert!(
            last.accepted && last.residual_norm < tol,
            "{}",
            last.residual_norm
        );
        assert_eq!(history.solver_residual_norms().len(), history.len());

        let orbit = &solved.orbit;
        let d = orbit.masses.len();
        let k = orbit.k_count;
        let well = CoupledWell::new(1.0);
        let (theta, _, weights) =
            crate::galerkin::cc_grid(crate::galerkin::dealias_m(k), beta).expect("quadrature grid");
        let omega = 2.0 * PI / beta;
        let mut worst = 0.0_f64;
        let mut pes = well;
        for mode in 0..k {
            for atom in 0..d {
                let mut total = 0.0;
                for (angle, weight) in theta.iter().zip(&weights) {
                    let mut position = vec![0.0; d];
                    for index in 0..k {
                        let basis = (angle * index as f64).cos();
                        for (slot, value) in position
                            .iter_mut()
                            .zip(&orbit.coeff[index * d..(index + 1) * d])
                        {
                            *slot += value * basis;
                        }
                    }
                    let gradient = pes.evaluate(&position, 1, d, 1).gradient.expect("gradient");
                    total += weight * (angle * mode as f64).cos() * gradient[atom];
                }
                total += orbit.masses[atom]
                    * (omega * mode as f64).powi(2)
                    * (beta / 2.0)
                    * orbit.coeff[mode * d + atom];
                let magnitude = (total / orbit.masses[atom].sqrt()).abs();
                assert!(!magnitude.is_nan());
                if magnitude > worst {
                    worst = magnitude;
                }
            }
        }
        assert!(worst <= 8.0 * tol, "{worst} {tol}");
    }

    #[test]
    fn record_base_adversarial_index_outcomes() -> Result<(), SiError> {
        let cases = [
            (
                "barrier_spike",
                vec![
                    -4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0,
                    -2.0,
                ],
                4,
                2,
            ),
            (
                "a_minus_10_k_8",
                {
                    let mut matrix = vec![0.0; 64];
                    for mode in 1..=8 {
                        matrix[(mode - 1) * 8 + mode - 1] = (mode * mode) as f64 - 10.0;
                    }
                    matrix
                },
                8,
                3,
            ),
            (
                "injected_second_negative_f32",
                vec![
                    -3.0_f32 as f64,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    2.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    -0.125_f32 as f64,
                ],
                4,
                2,
            ),
        ];
        for (name, matrix, dimension, expected_dense) in cases {
            let (eigenvalues, _) = crate::linalg::eigh(&matrix, dimension)?;
            let dense = eigenvalues.iter().filter(|value| **value < 0.0).count();
            let first_ritz = matrix[0];
            let resolution = lowest_modes(&[first_ritz], &[], 0.0, 0.0, true, dimension)?;
            let base = resolve_lowest_modes(resolution, true)?.ok_or_else(|| {
                SiError::runtime("the invariant one-vector traversal did not stop")
            })?;
            println!("case={name} dense={dense} base={base}");
            assert_eq!(dense, expected_dense);
            assert_eq!(base, 1);
        }
        Ok(())
    }

    #[test]
    fn coupled_orbit_gate_types_zero_and_multiple_negative_modes() {
        for negatives in [0, 2] {
            assert!(matches!(
                require_coupled_index(negatives),
                Err(SiError::Index {
                    expected: 1,
                    found, ..}) if found == negatives
            ));
        }
        require_coupled_index(1).expect("index-one coupled orbit");
    }

    #[test]
    fn coupled_rate_refuses_candidates_whose_own_bar_exceeds_certification() {
        // Totals include the Morse-certificate Hessian products.
        let cases = [
            (
                150.0_f64,
                1_114.397_094_521_986,
                1_212_u64,
                6_844_u64,
                1_113_u64,
            ),
            (100.0, 2_150.621_843_544_566, 1_772, 7_404, 1_631),
            (50.0, 5_274.948_415_490_536, 3_420, 14_684, 3_155),
        ];
        for (temperature, referee, expected_orbit_hvps, expected_total_hvps, expected_forces) in
            cases
        {
            let beta = 1.0
                / (crate::spectral::KB_DEFAULT * crate::spectral::pre_codata_kelvin(temperature));
            let solved = solve_coupled(beta).expect("solved coupled orbit");
            assert_eq!(
                solved.calls.hessian, expected_orbit_hvps,
                "{temperature} K orbit HVPs"
            );
            let candidate = coupled_rate_candidate(beta).expect("coupled candidate");
            assert!(std::ptr::eq(
                candidate.newton_history(),
                candidate.newton.as_slice()
            ));
            assert_eq!(
                candidate.hvps, expected_total_hvps,
                "{temperature} K total HVPs"
            );
            assert_eq!(
                candidate.forces, expected_forces,
                "{temperature} K total forces"
            );
            let gap = (candidate.log_kappa - referee).abs();
            eprintln!(
                "{temperature} K coupled candidate {} gap {gap:.8e} bar {} orbit_hvps {} total_hvps {} forces {}",
                candidate.log_kappa,
                candidate.bar,
                solved.calls.hessian,
                candidate.hvps,
                candidate.forces
            );
            assert!(
                gap <= crate::hill::LN_KAPPA_CERTIFICATION_BAR,
                "{temperature} K gap {gap}"
            );
            assert!(
                candidate.bar > crate::hill::LN_KAPPA_CERTIFICATION_BAR,
                "{temperature} K candidate bar {}",
                candidate.bar
            );
            assert!(matches!(
                coupled_ln_kappa(beta),
                Err(SiError::Coupled(CoupledRefusal::UncertifiedRateBar {
                    bar,
                    required
                })) if bar > required
            ));
        }
    }

    #[test]
    fn chebyshev_derivative_seed_maps_odd_bounce_harmonics_to_even_symmetric_modes() {
        let k_count = 6usize;
        let d = 2usize;
        let mut coeff = vec![0.0; k_count * d];
        coeff[d] = 1.5;
        coeff[2 * d + 1] = 0.25;
        coeff[3 * d] = -0.2;
        coeff[4 * d + 1] = -0.05;
        coeff[5 * d] = 0.04;
        let seed = crate::galerkin::cosine_index_seed(&coeff, k_count, d)
            .expect("Chebyshev derivative seed");
        let norm_sq: f64 = seed.iter().map(|v| v * v).sum();
        assert!((norm_sq - 1.0).abs() < 1.0e-15, "norm_sq {norm_sq}");
        for k in [1usize, 3, 5] {
            assert_eq!(seed[k * d], 0.0, "odd longitudinal mode k={k} must vanish");
        }
        for k in [0usize, 2, 4] {
            assert_eq!(
                seed[k * d + 1],
                0.0,
                "even transverse mode k={k} must vanish"
            );
        }
        let raw_0x = 1.0 * coeff[d] + 3.0 * coeff[3 * d] + 5.0 * coeff[5 * d];
        let raw_2x = 2.0 * (3.0 * coeff[3 * d] + 5.0 * coeff[5 * d]);
        let raw_4x = 2.0 * (5.0 * coeff[5 * d]);
        let raw_1y = 2.0 * (2.0 * coeff[2 * d + 1] + 4.0 * coeff[4 * d + 1]);
        let raw_3y = 2.0 * (4.0 * coeff[4 * d + 1]);
        let raw_norm = (raw_0x * raw_0x
            + raw_2x * raw_2x
            + raw_4x * raw_4x
            + raw_1y * raw_1y
            + raw_3y * raw_3y)
            .sqrt();
        assert!((seed[0] - raw_0x / raw_norm).abs() < 1.0e-15);
        assert!((seed[2 * d] - raw_2x / raw_norm).abs() < 1.0e-15);
        assert!((seed[4 * d] - raw_4x / raw_norm).abs() < 1.0e-15);
        assert!((seed[d + 1] - raw_1y / raw_norm).abs() < 1.0e-15);
        assert!((seed[3 * d + 1] - raw_3y / raw_norm).abs() < 1.0e-15);
    }

    #[test]
    #[cfg_attr(
        not(feature = "cbe-surface"),
        ignore = "needs the H + CH4 surface: build with --features cbe-surface"
    )]
    fn chebyshev_seed_on_cbe_300k_orbit_and_pre_codata_rate_against_referee() {
        let _serial = crate::cbe::CBE_TEST_LOCK.lock().expect("CBE test lock");
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let lib_path = crate::cbe::locate_cbe_library().expect("libcbe");
        let mut pes = crate::cbe::CbePes::open(&lib_path).expect("libcbe");
        let saddle_bytes = std::fs::read(root.join("testdata/cbe_saddle_x.f64")).expect("saddle_x");
        let x_ts: Vec<f64> = saddle_bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
            .collect();
        let e_ts = *pes
            .evaluate(&x_ts, 1, x_ts.len(), 0)
            .energy
            .first()
            .expect("saddle energy");
        let temp_pre_codata = crate::spectral::pre_codata_kelvin(300.0);
        // Pre-CODATA referee 2.27340607912810677, found on the surface with
        // the rounded unit of its forces. The exact unit moves it by -6.441e-7.
        let referee_ln_kappa = 2.273_405_435_0_f64;
        let got = crate::cbe::spectral_kappa(&mut pes, &x_ts, e_ts, temp_pre_codata)
            .expect("CBE 300 K spectral_kappa");
        let full = crate::cbe::cbe_ln_kappa(&mut pes, &x_ts, e_ts, temp_pre_codata)
            .expect("CBE 300 K cbe_ln_kappa");
        // The same rate without the Hessians of the orbit's Jacobian: every
        // node of the Hill grid is measured, as `spectral_kappa` does.
        let measured = crate::cbe::uniform_ln_kappa_dropping_hessians(
            &mut pes,
            &crate::ColdSystem {
                masses: &crate::cbe::masses(),
                x_ts: &x_ts,
                e_ts,
                molecule: true,
                periodic: false,
            },
            temp_pre_codata,
        )
        .expect("CBE 300 K with every Hill Hessian measured");
        let ln_kappa = got.log_kappa;
        let gap = (ln_kappa - referee_ln_kappa).abs();
        let seed =
            crate::galerkin::cosine_index_seed(&got.instanton.coeff, got.instanton.k_count, 18)
                .expect("CBE 300 K Chebyshev seed");
        let active = seed.iter().filter(|&&v| v.abs() > 1.0e-12).count();
        eprintln!(
            "cbe 300 K pre-CODATA ln_kappa {ln_kappa:.16} full_ln_kappa {:.16} referee {referee_ln_kappa:.16} gap {gap:.8e} kappa {:.15} K {} nq {} forces {} orbit_hvps {} total_hvps {} active_seed {active}/{}",
            full.log_kappa,
            got.kappa,
            got.instanton.k_count,
            got.nq,
            got.calls.gradient,
            got.calls.hessian,
            full.hvps,
            seed.len()
        );
        // On the same Hessians the two entry points do the same arithmetic.
        assert_eq!(measured.products, 65 * 18);
        assert_eq!(
            ln_kappa.to_bits(),
            measured.log_kappa.to_bits(),
            "spectral_kappa {ln_kappa:.17e} against the uniform route {:.17e}",
            measured.log_kappa
        );
        // `cbe_ln_kappa` keeps the Hessians of 33 nodes, whose geometries come
        // from a cosine transform and not from the direct sum. That moves the
        // exact determinant by 1e-15 and the computed one by its rounding: the
        // logarithms of 18 * 37 + 7 pivots add up to -4085.3, and each addition
        // rounds by at most 2^-53 of the partial sum. Half of that logarithm
        // enters either rate, so the two differ by one such bound.
        assert_eq!(got.modes, 18);
        let additions = f64::from(18 * 37 + 7);
        let summation = additions * 0.5 * f64::EPSILON * 4_085.3;
        assert!(
            (ln_kappa - full.log_kappa).abs() <= summation,
            "spectral_kappa {ln_kappa:.17e} against cbe_ln_kappa {:.17e}, allowance {summation:e}",
            full.log_kappa
        );
        assert!(gap < 5.0e-9, "CBE 300 K pre-CODATA gap {gap}");
        assert_eq!(got.instanton.k_count, 16);
        assert_eq!(got.nq, 128);
        // The determinant step uses the residual of the lifted 16-cosine orbit.
        assert_eq!(got.instanton.index, 1);
        assert_eq!(got.calls.gradient, 552);
        assert_eq!(got.calls.hessian, 1_909);
        assert_eq!(full.forces, 711);
        assert_eq!(full.orbit_hvps, 1_909);
        // The orbit residual is charged from one Hessian at each of 9 nodes of
        // the half period, every eighth of the 128-node Hill grid.
        assert_eq!(full.orbit_response.products, 9 * 18);
        assert_eq!(full.hvps, 2_498 + 9 * 18);
        assert_eq!(full.forces + 2 * full.hvps, 5_707 + 2 * 9 * 18);
        assert_eq!(active, 270);
    }

    #[test]
    fn deep_coupled_index_is_unresolved_at_the_f64_roundoff_limit() {
        for temperature in [20.0_f64, 10.0, 5.0] {
            let beta = 1.0
                / (crate::spectral::KB_DEFAULT * crate::spectral::pre_codata_kelvin(temperature));
            match coupled_ln_kappa(beta) {
                Err(SiError::Coupled(CoupledRefusal::UnresolvedMorseIndex {
                    lowest_ritz,
                    lowest_radius,
                    residual,
                    roundoff,
                    krylov_rank,
                    dimension,
                    operator_scale,
                    unresolved,
                    ..
                })) => {
                    eprintln!(
                        "{temperature} K unresolved Ritz {lowest_ritz:.8e} radius {lowest_radius:.8e} residual {residual:.8e} roundoff {roundoff:.8e} rank {krylov_rank}/{dimension} scale {operator_scale:.8e}"
                    );
                    assert!(unresolved > 0);
                    assert!(lowest_ritz - lowest_radius <= 0.0);
                    assert!(lowest_ritz + lowest_radius >= 0.0);
                    assert!(residual <= roundoff);
                }
                Err(error) => panic!("{temperature} K unexpected coupled refusal: {error}"),
                Ok(rate) => panic!(
                    "{temperature} K unexpectedly returned ln kappa {} with bar {}",
                    rate.log_kappa, rate.bar
                ),
            }
        }
    }

    #[test]
    fn twenty_kelvin_real_orbit_runs_and_accounts_for_the_gy_morse_gate() {
        let beta = 1.0 / (crate::spectral::KB_DEFAULT * crate::spectral::pre_codata_kelvin(20.0));
        let mut baseline = solve_coupled_unchecked(beta).expect("20 K unchecked orbit");
        let mut pes = CoupledWell::new(1.0);
        pes.set_phase(crate::Phase::Orbit);
        let refusal = match cosine_index(
            &baseline.orbit.coeff,
            baseline.orbit.k_count,
            beta,
            &baseline.orbit.masses,
            &mut pes,
            &mut baseline.calls,
        ) {
            Err(SiError::Coupled(refusal @ CoupledRefusal::UnresolvedMorseIndex { .. })) => refusal,
            Err(error) => panic!("20 K cosine index returned the wrong refusal: {error}"),
            Ok(index) => panic!("20 K cosine index unexpectedly resolved index {index}"),
        };
        let hessian_calls_before_gate = baseline.calls.hessian;
        let gate =
            evaluate_coupled_gy_index(&baseline.orbit, beta, &refusal).expect("20 K GY gate");
        assert_eq!(gate.negative_modes, 1);
        assert!(gate.hvps > 0);
        assert!(!gate.parities.is_empty());
        assert!(
            gate.parities.iter().all(|&(_, parity)| parity % 2 == 1),
            "20 K real-orbit GY rung parities were {:?}",
            gate.parities
        );

        let solved = solve_coupled_orbit_only(beta).expect("20 K GY-gated orbit");
        eprintln!(
            "COUPLED_GY_GATE_20K parities={:?} gate_hvps={} hessian_before={} hessian_after={}",
            gate.parities, gate.hvps, hessian_calls_before_gate, solved.calls.hessian
        );
        assert_eq!(solved.orbit.index, 1);
        assert_eq!(
            solved.calls.hessian,
            hessian_calls_before_gate
                .checked_add(gate.hvps)
                .expect("20 K expected Hessian count")
        );
    }

    fn unresolved_bounds(certified_negative: usize, unresolved: usize) -> CoupledRefusal {
        CoupledRefusal::UnresolvedMorseIndex {
            certified_negative,
            certified_positive: 0,
            unresolved,
            lowest_ritz: 0.0,
            lowest_radius: 1.0,
            residual: 0.0,
            roundoff: 1.0,
            krylov_rank: 1,
            dimension: certified_negative + unresolved,
            operator_scale: 1.0,
        }
    }

    #[test]
    fn gy_parity_resolves_only_a_unique_ritz_count() {
        let narrow = unresolved_bounds(0, 1);
        assert_eq!(
            resolve_gy_morse_index(&narrow, &[(16, 1), (32, 1)]).expect("unique odd count"),
            1
        );

        let wide = unresolved_bounds(0, 3);
        assert!(matches!(
            resolve_gy_morse_index(&wide, &[(16, 1), (32, 1)]),
            Err(SiError::Coupled(
                CoupledRefusal::UnresolvedMorseIndex { .. }
            ))
        ));
    }

    #[test]
    fn gy_parity_gate_refuses_rung_disagreement() {
        let narrow = unresolved_bounds(0, 1);
        assert!(matches!(
            resolve_gy_morse_index(&narrow, &[(16, 1), (32, 0)]),
            Err(SiError::Prefactor(
                crate::error::PrefactorRefusal::LostNegativeMode { .. }
            ))
        ));
    }
}
