// Hessians at caller-chosen times agree with the uniform fluctuation grid.
use spectral_instanton::{
    cosine_path, cosine_velocity, fluctuation_samples, fluctuation_samples_at, solve_orbit_with,
    CallCounter, DoubleWell, ExternalMotion, OrbitFrame, OrbitOptions, OrbitSeed, Pes, PesDeriv,
    SiError,
};

fn saddle_rayleigh(h_ts: &[f64], mode: &[f64]) -> f64 {
    let d = mode.len();
    let mut rayleigh = 0.0;
    for (i, left) in mode.iter().enumerate() {
        for (j, right) in mode.iter().enumerate() {
            rayleigh += left * h_ts[i * d + j] * right;
        }
    }
    rayleigh
}

/// Absolute roundoff of `ops` floating-point operations on terms of size `scale`.
///
/// Each operation contributes one unit in the last place of `scale`. The
/// scale is the magnitude of the terms, so a cancellation is not used as a floor.
fn roundoff(ops: f64, scale: f64) -> f64 {
    ops * f64::EPSILON * scale
}

fn quartic_curvature(v0: f64, x: f64) -> (f64, f64) {
    let x0 = 5.0 * v0.sqrt();
    let u = x / x0;
    let prefactor = 4.0 * v0 / (x0 * x0);
    let shape = 3.0 * u * u - 1.0;
    let value = prefactor * shape;
    // The subtracted terms are `3 u²` and `1`, scaled by the prefactor.
    let scale = prefactor * (3.0 * u * u + 1.0);
    (value, scale)
}

#[test]
fn node_samples_match_the_uniform_grid() {
    // A double well with two anchored transverse springs, below crossover. The
    // springs anchor the particle, so its translations are not symmetries.
    let beta = 40.0;
    let v0 = 1.0;
    let k_t = 0.09;
    let mut cell = DoubleWell::new(v0);
    cell.k_trans = k_t;
    let masses = [1.0, 2.0, 1.5];
    let mode = [1.0, 0.0, 0.0];
    // Saddle Hessian of this well: reaction curvature −4 V0 / x0² = −0.16,
    // transverse springs k_t. The pin stores the Rayleigh quotient mode·H·mode.
    let h_ts = [-0.16, 0.0, 0.0, 0.0, k_t, 0.0, 0.0, 0.0, k_t];
    let rayleigh = saddle_rayleigh(&h_ts, &mode);
    assert_eq!(rayleigh, -0.16);
    let seed = OrbitSeed::Saddle {
        x_ts: &[0.0; 3],
        rayleigh,
        mode: &mode,
    };
    let mut counter = CallCounter::default();
    let options = OrbitOptions {
        rigid_generators: false,
        ..OrbitOptions::default()
    };
    let inst = solve_orbit_with(
        &seed,
        &OrbitFrame {
            masses: &masses,
            motion: ExternalMotion::None,
        },
        v0,
        beta,
        &mut cell,
        &mut counter,
        1e-10,
        &options,
    )
    .expect("orbit");
    let (k, d, nq) = (inst.k_count, masses.len(), 32);
    assert_eq!(nq % 2, 0);

    let (uniform, _) =
        fluctuation_samples(&inst.coeff, k, beta, &masses, &mut cell, &mut counter, nq)
            .expect("uniform products");
    let tau: Vec<f64> = (0..nq).map(|i| i as f64 * beta / nq as f64).collect();
    let nodes =
        fluctuation_samples_at(&inst.coeff, k, beta, &masses, &mut cell, &mut counter, &tau)
            .expect("node products");
    assert_eq!(nodes.len(), nq * d * d);
    assert_eq!(uniform.len(), nodes.len());
    let geometry = cosine_path(&inst.coeff, k, d, beta, &tau);
    let half = nq / 2;
    for node in 0..=half {
        for entry in 0..(d * d) {
            assert_eq!(
                uniform[node * d * d + entry],
                nodes[node * d * d + entry],
                "unique node {node} entry {entry}"
            );
        }
    }
    for node in 0..nq {
        let expected =
            mass_weighted_product(&mut cell, &geometry[node * d..(node + 1) * d], &masses);
        for entry in 0..(d * d) {
            assert_eq!(
                nodes[node * d * d + entry],
                expected[entry],
                "requested time {node} entry {entry}"
            );
        }
        let x = geometry[node * d];
        let (reaction, reaction_scale) = quartic_curvature(v0, x);
        let expected_reaction = reaction / masses[0];
        let reaction_bound = roundoff(12.0, reaction_scale / masses[0]);
        assert!(
            reaction_bound.is_finite(),
            "reaction roundoff bound was not finite"
        );
        let got_reaction = nodes[node * d * d];
        assert!(
            (got_reaction - expected_reaction).abs() <= reaction_bound,
            "reaction node {node}: {got_reaction} vs {expected_reaction}, bound {reaction_bound}"
        );
        for a in 0..d {
            for b in 0..d {
                let got = nodes[(node * d + a) * d + b];
                if a != b {
                    assert_eq!(got, 0.0, "off-diagonal node {node} ({a}, {b})");
                }
            }
        }
        // sqrt, reciprocal, two weight multiplies, and the reference division.
        for a in 1..d {
            let expected = k_t / masses[a];
            let got = nodes[(node * d + a) * d + a];
            let bound = roundoff(5.0, expected.abs());
            assert!(bound.is_finite() && bound > 0.0, "spring bound {bound}");
            assert!(
                (got - expected).abs() <= bound,
                "spring {a} node {node}: {got} vs {expected}, bound {bound}"
            );
        }
    }

    // The coordinate echo is not the cosine symmetry. Partner times differ by
    // about one unit in the last place, so a fold that samples β−τ stores a
    // different value and this comparison fails.
    let echo_coeff = [0.0, 1.0];
    let echo_geometry = cosine_path(&echo_coeff, 2, 1, beta, &tau);
    let echo = fluctuation_samples_at(
        &echo_coeff,
        2,
        beta,
        &[1.0],
        &mut EchoGeometry,
        &mut counter,
        &tau,
    )
    .expect("echo products");
    assert!(
        echo_geometry
            .iter()
            .zip(echo_geometry.iter().rev())
            .any(|(left, right)| left != right),
        "the echo grid must contain a time whose partner coordinate differs"
    );
    for node in 0..nq {
        assert_eq!(
            echo[node], echo_geometry[node],
            "echo at the requested time {node}"
        );
        let partner = nq - node;
        if partner < nq && echo_geometry[node] != echo_geometry[partner] {
            assert_ne!(
                echo[node], echo_geometry[partner],
                "echo at node {node} must not be the partner coordinate"
            );
        }
    }
}

/// `H v` echoes the geometry, so partner coordinates stay distinct.
struct EchoGeometry;

impl Pes for EchoGeometry {
    fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        Ok(x.iter()
            .zip(v.iter().chain(std::iter::repeat(&0.0)))
            .map(|(coordinate, direction)| coordinate * direction)
            .collect())
    }
}

fn mass_weighted_product<P: Pes>(pes: &mut P, geometry: &[f64], masses: &[f64]) -> Vec<f64> {
    let d = masses.len();
    let mut cartesian = vec![0.0; d * d];
    for column in 0..d {
        let mut direction = vec![0.0; d];
        direction[column] = 1.0;
        let image = pes.product(geometry, &direction).expect("product");
        for row in 0..d {
            cartesian[row * d + column] = image[row];
        }
    }
    for row in 0..d {
        for column in (row + 1)..d {
            let mean = 0.5 * (cartesian[row * d + column] + cartesian[column * d + row]);
            cartesian[row * d + column] = mean;
            cartesian[column * d + row] = mean;
        }
    }
    let inv: Vec<f64> = masses.iter().map(|mass| 1.0 / mass.sqrt()).collect();
    let mut weighted = vec![0.0; d * d];
    for row in 0..d {
        for column in 0..d {
            weighted[row * d + column] = inv[row] * cartesian[row * d + column] * inv[column];
        }
    }
    weighted
}

#[test]
fn cosine_velocity_is_the_path_derivative() {
    let beta = 40.0;
    let h_ts = [-0.16];
    let mode = [1.0];
    let rayleigh = saddle_rayleigh(&h_ts, &mode);
    assert_eq!(rayleigh, -0.16);
    let seed = OrbitSeed::Saddle {
        x_ts: &[0.0],
        rayleigh,
        mode: &mode,
    };
    let mut well = DoubleWell::new(1.0);
    let mut counter = CallCounter::default();
    let options = OrbitOptions {
        rigid_generators: false,
        ..OrbitOptions::default()
    };
    let inst = solve_orbit_with(
        &seed,
        &OrbitFrame {
            masses: &[1.0],
            motion: ExternalMotion::None,
        },
        1.0,
        beta,
        &mut well,
        &mut counter,
        1e-10,
        &options,
    )
    .expect("orbit");
    let (k, step) = (inst.k_count, 1e-5);
    let tau = [0.0, 0.13 * beta, 0.31 * beta, 0.5 * beta, 0.77 * beta];
    let velocity = cosine_velocity(&inst.coeff, k, 1, beta, &tau).expect("velocity");
    assert_eq!(velocity[0], 0.0, "the cosine series is even at tau = 0");
    let omega = 2.0 * std::f64::consts::PI / beta;
    for (i, &time) in tau.iter().enumerate() {
        let x = cosine_path(&inst.coeff, k, 1, beta, &[time - step, time + step]);
        let finite_difference = (x[1] - x[0]) / (2.0 * step);
        let mut third = 0.0;
        let mut term_sum = 0.0;
        let mut velocity_roundoff = 0.0;
        for mode_index in 0..k {
            term_sum += inst.coeff[mode_index].abs();
        }
        for mode_index in 1..k {
            let rate = omega * mode_index as f64;
            let coefficient = inst.coeff[mode_index].abs();
            third += coefficient * rate.powi(3);
            // rate, sine, and the product with the coefficient.
            velocity_roundoff += 3.0 * f64::EPSILON * coefficient * rate;
        }
        // Central-difference truncation |x'''| h²/6. The path sum of k terms
        // carries γ_k, and that error is divided by the step.
        let truncation = third * step * step / 6.0;
        let difference_roundoff = f64::EPSILON * (x[0].abs() + x[1].abs()) / (2.0 * step);
        let modes = k as f64;
        let path_error = modes * f64::EPSILON / (1.0 - modes * f64::EPSILON) * term_sum;
        let bound = truncation + difference_roundoff + path_error / step + velocity_roundoff;
        assert!(
            bound.is_finite(),
            "velocity roundoff bound was not finite at {time}"
        );
        assert!(
            (velocity[i] - finite_difference).abs() <= bound,
            "tau {time}: analytic {} finite difference {finite_difference}, bound {bound}",
            velocity[i]
        );
    }
    let mut turning = 0.0;
    for mode_index in 1..k {
        let rate = omega * mode_index as f64;
        // sin(k π) sees the rounding of the product k·π and of the sine.
        // Two unit roundoffs of that argument, times the mode's speed, bound
        // the velocity at β/2.
        turning += 2.0
            * rate
            * inst.coeff[mode_index].abs()
            * (mode_index as f64)
            * std::f64::consts::PI
            * f64::EPSILON;
    }
    assert!(turning.is_finite(), "turning-point bound was not finite");
    assert!(
        velocity[3].abs() <= turning,
        "beta/2 velocity {} exceeds the sine rounding {turning}",
        velocity[3]
    );
}

#[test]
fn fluctuation_samples_at_refuses_non_finite_input() {
    let mut well = DoubleWell::new(1.0);
    let mut counter = CallCounter::default();
    let coeff = [0.0, 0.2];
    let masses = [1.0];
    let err = fluctuation_samples_at(
        &coeff,
        2,
        40.0,
        &masses,
        &mut well,
        &mut counter,
        &[f64::NAN],
    )
    .expect_err("nan time");
    assert!(matches!(
        err,
        SiError::NonFinite { quantity } if quantity == "an imaginary time"
    ));
    let err = fluctuation_samples_at(
        &[0.0, f64::INFINITY],
        2,
        40.0,
        &masses,
        &mut well,
        &mut counter,
        &[1.0],
    )
    .expect_err("infinite coefficient");
    assert!(matches!(
        err,
        SiError::NonFinite { quantity } if quantity == "a cosine coefficient"
    ));
    let err = fluctuation_samples_at(
        &coeff,
        2,
        f64::NAN,
        &masses,
        &mut well,
        &mut counter,
        &[0.0],
    )
    .expect_err("nan period");
    assert!(matches!(
        err,
        SiError::NonFinite { quantity } if quantity == "the imaginary-time period"
    ));
    let err = fluctuation_samples_at(&coeff, 2, 0.0, &masses, &mut well, &mut counter, &[0.0])
        .expect_err("zero period");
    match err {
        SiError::Value(message) => {
            assert_eq!(message, "the imaginary-time period is not positive");
        }
        other => panic!("{other:?}"),
    }
    let err = fluctuation_samples_at(&coeff, 2, 40.0, &[0.0], &mut well, &mut counter, &[0.0])
        .expect_err("zero mass");
    match err {
        SiError::Value(message) => assert_eq!(message, "a fluctuation mass is not positive"),
        other => panic!("{other:?}"),
    }
    let err = fluctuation_samples_at(
        &coeff,
        2,
        40.0,
        &[f64::NAN],
        &mut well,
        &mut counter,
        &[0.0],
    )
    .expect_err("nan mass");
    assert!(matches!(
        err,
        SiError::NonFinite { quantity } if quantity == "a fluctuation mass"
    ));
    let err = fluctuation_samples_at(&coeff, 2, 40.0, &[], &mut well, &mut counter, &[0.0])
        .expect_err("no coordinate");
    match err {
        SiError::Value(message) => {
            assert_eq!(message, "a fluctuation sample needs a coordinate");
        }
        other => panic!("{other:?}"),
    }
    let err = fluctuation_samples_at(&[0.0], 2, 40.0, &masses, &mut well, &mut counter, &[0.0])
        .expect_err("short coefficients");
    match err {
        SiError::Value(message) => {
            assert_eq!(
                message,
                "cosine coefficients do not match the mode and coordinate counts"
            );
        }
        other => panic!("{other:?}"),
    }
}

struct NanProduct;

impl Pes for NanProduct {
    fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    fn product(&mut self, x: &[f64], _v: &[f64]) -> Result<Vec<f64>, SiError> {
        Ok(vec![f64::NAN; x.len()])
    }
}

struct SilentSurface;

impl Pes for SilentSurface {
    fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }
}

#[test]
fn fluctuation_samples_at_refuses_a_non_finite_product() {
    let mut counter = CallCounter::default();
    let err = fluctuation_samples_at(
        &[0.0, 0.2],
        2,
        40.0,
        &[1.0],
        &mut NanProduct,
        &mut counter,
        &[0.1],
    )
    .expect_err("nan product");
    assert!(matches!(
        err,
        SiError::NonFinite { quantity } if quantity == "a Hessian product"
    ));
    let err = fluctuation_samples_at(
        &[0.0, 0.2],
        2,
        40.0,
        &[1.0],
        &mut SilentSurface,
        &mut counter,
        &[0.1],
    )
    .expect_err("missing product");
    assert!(matches!(err, SiError::NoDirectional));
}

#[test]
fn cosine_velocity_refuses_non_finite_input() {
    let err = cosine_velocity(&[0.0, 0.2], 2, 1, 40.0, &[f64::NAN]).expect_err("nan time");
    assert!(matches!(
        err,
        SiError::NonFinite { quantity } if quantity == "an imaginary time"
    ));
    let err = cosine_velocity(&[0.0, f64::NAN], 2, 1, 40.0, &[0.0]).expect_err("nan coefficient");
    assert!(matches!(
        err,
        SiError::NonFinite { quantity } if quantity == "a cosine coefficient"
    ));
    let err =
        cosine_velocity(&[0.0, 0.2], 2, 1, f64::INFINITY, &[0.0]).expect_err("infinite period");
    assert!(matches!(
        err,
        SiError::NonFinite { quantity } if quantity == "the imaginary-time period"
    ));
    let err = cosine_velocity(&[0.0, 0.2], 2, 1, -1.0, &[0.0]).expect_err("negative period");
    match err {
        SiError::Value(message) => {
            assert_eq!(message, "the imaginary-time period is not positive");
        }
        other => panic!("{other:?}"),
    }
    let velocity = cosine_velocity(&[1.5, -0.25], 2, 1, 40.0, &[0.0]).expect("even time");
    assert_eq!(velocity, vec![0.0]);
}

struct Untouched;

impl Pes for Untouched {
    fn evaluate(&mut self, _xs: &[f64], n_geom: usize, _n_dof: usize, _deriv: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![0.0; n_geom],
            gradient: None,
            hessian: None,
        }
    }

    fn product(&mut self, _x: &[f64], _v: &[f64]) -> Result<Vec<f64>, SiError> {
        panic!("a refused time must not be sampled");
    }
}

fn value_message(err: SiError) -> String {
    match err {
        SiError::Value(message) => message,
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_imaginary_time_outside_one_period_is_refused() {
    let coeff = [0.0, 1.0];
    let beta = 40.0;
    assert_eq!(cosine_path(&coeff, 2, 1, beta, &[0.0]), vec![1.0]);
    assert_eq!(
        cosine_velocity(&coeff, 2, 1, beta, &[0.0]).expect("image at zero"),
        vec![0.0]
    );
    assert_eq!(
        cosine_path(&coeff, 2, 1, beta, &[4e17]),
        vec![1.0],
        "4e17 is a whole number of periods"
    );
    let first_excluded = beta.next_up();
    assert!(first_excluded > beta);
    assert_eq!(
        value_message(
            cosine_velocity(&coeff, 2, 1, beta, &[first_excluded])
                .expect_err("first excluded time")
        ),
        "an imaginary time lies outside one period"
    );
    for outside in [-1.0, 2.0 * beta, 4e17] {
        assert_eq!(
            value_message(
                cosine_velocity(&coeff, 2, 1, beta, &[outside]).expect_err("outside the period")
            ),
            "an imaginary time lies outside one period",
            "{outside:e}"
        );
    }
    assert_eq!(
        value_message(cosine_velocity(&coeff, 2, 1, beta, &[]).expect_err("empty")),
        "an imaginary time is missing"
    );
    assert_eq!(
        value_message(cosine_velocity(&coeff, 2, 1, beta, &[0.0, -0.0]).expect_err("duplicate")),
        "an imaginary time is repeated"
    );
    let endpoint = cosine_velocity(&coeff, 2, 1, beta, &[beta]).expect("endpoint");
    assert_eq!(endpoint, vec![0.0]);

    let mut counter = CallCounter::default();
    let mut surface = Untouched;
    assert_eq!(
        value_message(
            fluctuation_samples_at(&coeff, 2, beta, &[1.0], &mut surface, &mut counter, &[4e17])
                .expect_err("huge sample time")
        ),
        "an imaginary time lies outside one period"
    );
    assert_eq!(
        value_message(
            fluctuation_samples_at(&coeff, 2, beta, &[1.0], &mut surface, &mut counter, &[])
                .expect_err("empty sample")
        ),
        "an imaginary time is missing"
    );
    assert_eq!(
        value_message(
            fluctuation_samples_at(
                &coeff,
                2,
                beta,
                &[1.0],
                &mut surface,
                &mut counter,
                &[0.0, 0.0],
            )
            .expect_err("duplicate sample")
        ),
        "an imaginary time is repeated"
    );
    let mut echo = EchoGeometry;
    let at_zero = fluctuation_samples_at(&coeff, 2, beta, &[1.0], &mut echo, &mut counter, &[0.0])
        .expect("sample at the image");
    assert_eq!(at_zero, vec![1.0]);
}
