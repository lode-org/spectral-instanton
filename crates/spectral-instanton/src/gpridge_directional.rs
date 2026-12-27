//! One posterior-mean Hessian product for [`super::GpCurvaturePes`].
//!
//! The saddle contribution is the stored quadratic's matrix times the
//! direction. The residual contribution is one call to
//! `gpr_model_predict_hessian_action_checked` after the matching checked
//! support query. With no observations the product is the saddle term. A
//! failed call returns the text of `gpr_last_error`; an unsupported query
//! returns [`SiError::OutsidePredictionSupport`].

use std::time::Instant;

use crate::error::SiError;
use crate::pes::{DirectionalProduct, Pes};

use super::GpCurvaturePes;

pub(super) fn directional<O: Pes>(
    surface: &mut GpCurvaturePes<O>,
    x: &[f64],
    v: &[f64],
) -> Result<DirectionalProduct, SiError> {
    let d = surface.n_dof;
    let gd = surface.gp_dof;
    if !x.iter().all(|c| c.is_finite()) {
        return Err(SiError::OutsidePredictionSupport(x.to_vec()));
    }
    if !v.iter().all(|c| c.is_finite()) {
        return Err(SiError::value(
            "gpridge directional direction is non-finite",
        ));
    }
    surface.fit()?;
    let mut hv = vec![0.0; d];
    let mut ops = 0u64;
    let mut scale = 0.0_f64;
    if !surface.rows_e.is_empty() {
        let gd_c = super::checked_c_int(gd, "gp_dof")?;
        let mut x_gp = Vec::with_capacity(gd);
        x_gp.extend_from_slice(x);
        x_gp.extend_from_slice(&surface.fixed_tail);
        let mut v_gp = vec![0.0; gd];
        v_gp[..d].copy_from_slice(v);

        let started = Instant::now();
        let mut supported = 0;
        let support_rc = unsafe {
            (surface.capi.model_prediction_supported_checked)(
                surface.model,
                x_gp.as_ptr(),
                x_gp.len(),
                gd_c,
                &mut supported,
            )
        };
        surface.timers.curvature += started.elapsed();
        if support_rc != super::GPR_SUCCESS {
            return Err(SiError::runtime(format!(
                "gpr_model_prediction_supported_checked: {}",
                surface.capi.error()
            )));
        }
        if supported == 0 {
            return Err(SiError::OutsidePredictionSupport(x.to_vec()));
        }
        let mut hv_gp = vec![0.0; gd];
        let started = Instant::now();
        let rc = unsafe {
            (surface.capi.model_predict_hessian_action_checked)(
                surface.model,
                x_gp.as_ptr(),
                x_gp.len(),
                v_gp.as_ptr(),
                v_gp.len(),
                hv_gp.as_mut_ptr(),
                hv_gp.len(),
                gd_c,
            )
        };
        surface.timers.curvature += started.elapsed();
        if rc != super::GPR_SUCCESS {
            return Err(SiError::runtime(format!(
                "gpr_model_predict_hessian_action_checked: {}",
                surface.capi.error()
            )));
        }
        if hv_gp.iter().any(|c| !c.is_finite()) {
            return Err(SiError::NonFiniteCurvature);
        }
        hv.copy_from_slice(&hv_gp[..d]);
        ops = account(ops, sexpat_action_ops(surface.rows_e.len(), gd)?)?;
        for component in &hv {
            scale = scale.max(component.abs());
        }
    }
    if surface.has_saddle_hessian {
        let expansion = surface.saddle.hessian(x);
        for row in 0..d {
            let mut sum = 0.0;
            for column in 0..d {
                let term = expansion[row * d + column] * v[column];
                sum += term;
                scale = scale.max(term.abs());
                ops = account(ops, 2)?;
            }
            hv[row] += sum;
            scale = scale.max(hv[row].abs());
            ops = account(ops, 1)?;
        }
    }
    if hv.iter().any(|c| !c.is_finite()) {
        return Err(SiError::NonFiniteCurvature);
    }
    Ok(DirectionalProduct {
        value: hv,
        cubic: Vec::new(),
        quartic: Vec::new(),
        ops,
        scale,
    })
}

fn account(ops: u64, more: u64) -> Result<u64, SiError> {
    ops.checked_add(more)
        .ok_or_else(|| SiError::runtime("gpridge directional operation count wrapped"))
}

/// Operations in one Sexpat mean-Hessian product.
///
/// `Sexpat::prepareMeanHessian` applies `u v`, `v v`, the two scalar
/// combinations, and the two transposed products, then subtracts the first
/// atom's velocity from every atom. The preparation evaluates one
/// exponential per observation.
fn sexpat_action_ops(n_obs: usize, n_dof: usize) -> Result<u64, SiError> {
    let n = u64::try_from(n_obs).map_err(|_| SiError::runtime("observation count"))?;
    let d = u64::try_from(n_dof).map_err(|_| SiError::runtime("coordinate count"))?;
    let atoms = d / 3;
    let mut ops = 0u64;
    ops = account(ops, gemv(n, d)?)?;
    ops = account(ops, gemv(n, d)?)?;
    ops = account(ops, n.checked_mul(3).ok_or_else(wrapped)?)?;
    ops = account(ops, n)?;
    ops = account(ops, gemv(d, n)?)?;
    ops = account(ops, gemv(d, n)?)?;
    ops = account(ops, d)?;
    ops = account(ops, atoms.checked_mul(3).ok_or_else(wrapped)?)?;
    ops = account(ops, n.checked_mul(4).ok_or_else(wrapped)?)?;
    Ok(ops)
}

fn gemv(rows: u64, cols: u64) -> Result<u64, SiError> {
    let per = cols
        .checked_mul(2)
        .and_then(|value| value.checked_sub(1))
        .ok_or_else(wrapped)?;
    rows.checked_mul(per).ok_or_else(wrapped)
}

fn wrapped() -> SiError {
    SiError::runtime("gpridge directional operation count wrapped")
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Instant;

    use super::*;
    use crate::gpridge::{GpTraining, HillPolicy};
    use crate::pes::{PesDeriv, Phase};

    struct Rest;

    impl Pes for Rest {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: if deriv >= 1 {
                    Some(vec![0.0; n_geom * n_dof])
                } else {
                    None
                },
                hessian: if deriv >= 2 {
                    Some(vec![0.0; n_geom * n_dof * n_dof])
                } else {
                    None
                },
            }
        }
    }

    struct Native;

    impl Pes for Native {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            Rest.evaluate(xs, n_geom, n_dof, deriv)
        }

        fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            Ok(DirectionalProduct::quadratic(
                x.iter()
                    .zip(v)
                    .map(|(coordinate, weight)| coordinate * weight)
                    .collect(),
                3,
                12.0,
            ))
        }

        fn independent_product(
            &mut self,
            x: &[f64],
            v: &[f64],
        ) -> Result<Option<Vec<f64>>, SiError> {
            self.product(x, v).map(Some)
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn true_hill_uses_the_oracle_directional_product() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let point = [2.0, 3.0, 4.0];
        let direction = [1.0, -2.0, 3.0];
        let saddle_hessian = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut pes = GpCurvaturePes::new(
            Native,
            Path::new(&capi),
            &point,
            0.0,
            &saddle_hessian,
            HillPolicy::True,
            |_| {},
        )
        .expect("gpridge");

        pes.set_phase(Phase::Hill);
        let product = pes.directional(&point, &direction).expect("native product");
        assert_eq!(product.value, [2.0, -6.0, 12.0]);
        assert_eq!(product.roundoff(), 36.0 * f64::EPSILON);
        let independent = pes.independent_product(&point, &direction).unwrap();
        assert_eq!(independent, Some(vec![2.0, -6.0, 12.0]));

        pes.set_phase(Phase::Orbit);
        assert_eq!(
            pes.directional(&point, &direction).unwrap().value,
            direction
        );
        let independent = pes.independent_product(&point, &direction).unwrap();
        assert_eq!(independent, None);
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn true_hill_refuses_a_surface_without_exact_directional_curvature() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let point = [2.0, 3.0, 4.0];
        let direction = [1.0, -2.0, 3.0];
        let saddle_hessian = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut pes = GpCurvaturePes::new(
            Rest,
            Path::new(&capi),
            &point,
            0.0,
            &saddle_hessian,
            HillPolicy::True,
            |_| {},
        )
        .expect("gpridge");
        pes.set_phase(Phase::Hill);
        let error = pes
            .directional(&point, &direction)
            .expect_err("missing native product");
        assert_eq!(
            error.to_string(),
            Rest.directional(&point, &direction)
                .unwrap_err()
                .to_string()
        );
    }

    /// Lennard-Jones dimer, ε = 1, σ = 1, analytic energy and gradient.
    fn lennard_jones(x: &[f64]) -> (f64, Vec<f64>) {
        let mut bond = [0.0; 3];
        for axis in 0..3 {
            bond[axis] = x[3 + axis] - x[axis];
        }
        let mut distance2 = 0.0;
        for component in bond {
            distance2 += component * component;
        }
        let distance = distance2.sqrt();
        let inverse = 1.0 / distance;
        let inverse2 = inverse * inverse;
        let inverse6 = inverse2 * inverse2 * inverse2;
        let inverse12 = inverse6 * inverse6;
        let energy = 4.0 * (inverse12 - inverse6);
        let slope = 24.0 * inverse * (inverse6 - 2.0 * inverse12);
        let mut gradient = vec![0.0; x.len()];
        for axis in 0..3 {
            let component = slope * bond[axis] * inverse;
            gradient[3 + axis] = component;
            gradient[axis] = -component;
        }
        (energy, gradient)
    }

    fn within(got: &[f64], truth: &[f64], bar: f64) {
        assert_eq!(got.len(), truth.len());
        for (component, reference) in got.iter().zip(truth) {
            let gap = (component - reference).abs();
            assert!(
                gap <= bar,
                "{component} against {reference}, gap {gap:.6e}, bar {bar:.6e}"
            );
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_trained_gp_action_matches_the_dense_hessian_product() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let d = 6;
        let x_ts = vec![0.0, 0.0, 0.0, 1.2, 0.02, 0.0];
        let mut h_ts = vec![0.0; d * d];
        for i in 0..d {
            h_ts[i * d + i] = (i + 1) as f64;
        }
        let v = vec![0.3, -0.7, 0.2, 0.5, 1.1, -0.4];
        let mut pes = GpCurvaturePes::new(
            Rest,
            Path::new(&capi),
            &x_ts,
            0.0,
            &h_ts,
            HillPolicy::Gp,
            |_| {},
        )
        .expect("gpridge");
        // The posterior's own product; the saddle phase reads the surface.
        pes.set_phase(crate::pes::Phase::Orbit);

        let saddle = pes.directional(&x_ts, &v).expect("untrained product");
        let mut saddle_only = vec![0.0; d];
        for row in 0..d {
            for column in 0..d {
                saddle_only[row] += h_ts[row * d + column] * v[column];
            }
        }
        within(&saddle.value, &saddle_only, saddle.roundoff());

        let mut xs = Vec::new();
        let mut energy = Vec::new();
        let mut gradient = Vec::new();
        for i in 0..4 {
            let bond = 1.0 + 0.15 * f64::from(i);
            let lateral = 0.05 * f64::from(i);
            let x = vec![0.0, 0.0, 0.0, bond, lateral, 0.0];
            let (e, g) = lennard_jones(&x);
            xs.extend_from_slice(&x);
            energy.push(e);
            gradient.extend_from_slice(&g);
        }
        pes.learn_points(&xs, energy.len(), &energy, &gradient);

        let product = pes.directional(&x_ts, &v).expect("trained product");
        let hessian = pes.hessian(&x_ts).expect("dense oracle");
        let mut expected = vec![0.0; d];
        for row in 0..d {
            for column in 0..d {
                expected[row] += hessian[row * d + column] * v[column];
            }
        }
        let mut gap = 0.0_f64;
        for (component, reference) in product.value.iter().zip(&expected) {
            gap = gap.max((component - reference).abs());
        }
        within(&product.value, &expected, product.roundoff());
        eprintln!(
            "gp action gap {gap:.6e} bar {:.6e} from {} * eps * {:.6e}",
            product.roundoff(),
            product.ops,
            product.scale
        );

        let outside = vec![0.0; d];
        let err = pes
            .directional(&outside, &v)
            .expect_err("a query outside kernel support is rejected");
        match &err {
            SiError::OutsidePredictionSupport(point) => assert_eq!(point, &outside),
            other => panic!("unexpected outside-support error: {other:?}"),
        }
        assert!(!err.to_string().is_empty());

        let mut non_finite = x_ts.clone();
        non_finite[0] = f64::NAN;
        let err = pes
            .directional(&non_finite, &v)
            .expect_err("a NaN query is rejected");
        match &err {
            SiError::OutsidePredictionSupport(point) => {
                assert!(point[0].is_nan());
                assert_eq!(&point[1..], &non_finite[1..]);
            }
            other => panic!("unexpected NaN-query error: {other:?}"),
        }
        assert!(!err.to_string().is_empty());

        pes.set_phase(Phase::Surrogate);
        let started = Instant::now();
        let timed = pes.directional(&x_ts, &v).expect("timed product");
        let product_cost = started.elapsed();
        let started = Instant::now();
        let force = pes.evaluate(&x_ts, 1, d, 1);
        let force_cost = started.elapsed();
        let got = force.gradient.expect("surrogate force");
        assert_eq!(got.len(), d);
        eprintln!(
            "gp directional roundoff {} * eps * {:.6e} = {:.6e}; one product {product_cost:?}; one force {force_cost:?}",
            timed.ops,
            timed.scale,
            timed.roundoff()
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn fixed_refits_append_later_rows_without_a_full_fit() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let d = 6;
        let x_ts = vec![0.0, 0.0, 0.0, 1.2, 0.02, 0.0];
        let mut h_ts = vec![0.0; d * d];
        for i in 0..d {
            h_ts[i * d + i] = (i + 1) as f64;
        }
        // The Cholesky backend is selected when the model is built.
        let mut pes = GpCurvaturePes::new_with_training(
            Rest,
            Path::new(&capi),
            &x_ts,
            0.0,
            &h_ts,
            HillPolicy::Gp,
            GpTraining {
                window: 0,
                fixed_refits: true,
            },
            |_| {},
        )
        .expect("gpridge");
        pes.set_phase(crate::pes::Phase::Orbit);
        let rows = |range: std::ops::Range<i32>| {
            let (mut xs, mut energy, mut gradient) = (Vec::new(), Vec::new(), Vec::new());
            for i in range {
                let x = vec![
                    0.0,
                    0.0,
                    0.0,
                    1.0 + 0.1 * f64::from(i),
                    0.04 * f64::from(i),
                    0.0,
                ];
                let (e, g) = lennard_jones(&x);
                xs.extend_from_slice(&x);
                energy.push(e);
                gradient.extend_from_slice(&g);
            }
            (xs, energy, gradient)
        };
        let (xs, energy, gradient) = rows(0..4);
        pes.learn_points(&xs, energy.len(), &energy, &gradient);
        pes.hessian(&x_ts).expect("first fit");
        let (xs, energy, gradient) = rows(4..6);
        pes.learn_points(&xs, energy.len(), &energy, &gradient);
        let appended = pes.hessian(&x_ts);
        appended.expect("appended fit");
        assert_eq!(pes.stats.fits, 1, "one full fit");
        assert_eq!(pes.stats.fixed_appends, 1, "the later rows were appended");
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn without_saddle_hessian_refuses_dense_hessian_and_reads_point_variance() {
        let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
        let x_ts = [0.0, 0.0, 0.0];
        let spec = crate::gpridge::GpAtomsSpec {
            atom_types: vec![0],
            atomic_nrs: vec![1],
            fixed_tail: Vec::new(),
        };
        let mut pes = crate::gpridge::GpCurvaturePes::without_saddle_hessian(
            crate::CoupledWell::new(1.0),
            std::path::Path::new(&capi),
            &x_ts,
            0.0,
            &spec,
            crate::gpridge::HillPolicy::Gp,
            |_| {},
        )
        .expect("gpridge without_saddle_hessian");
        let dense_err = pes
            .hessian(&x_ts)
            .expect_err("dense hessian must be refused without_saddle_hessian");
        assert!(dense_err.to_string().contains("without_saddle_hessian"));
        let missing = pes
            .predict_variance_at(&x_ts)
            .expect_err("untrained point variance is a refusal");
        assert!(matches!(
            missing,
            crate::SiError::OutsidePredictionSupport(ref point) if point == &x_ts
        ));
        assert_eq!(
            missing.to_string(),
            "gpridge prediction query is outside kernel support: [0.0, 0.0, 0.0]"
        );
    }
}
