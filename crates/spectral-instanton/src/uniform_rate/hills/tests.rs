use super::*;

/// The Eckart barrier `sech²(s)` with this height, which has `β_c = 2π/√(2V)`.
fn eckart(height: f64) -> (OwnOrbit, f64) {
    let beta_c = 2.0 * PI / (2.0 * height).sqrt();
    let orbit = OwnOrbit {
        ratio: 2.0,
        ln_kappa: 0.0,
        bar: 0.0,
        tolerance: 0.0,
        action_gap: 0.0,
        ln_a: (beta_c * height).ln(),
        slope: 0.0,
        h: 0.0,
        next_order: 0.0,
        next_order_here: 0.0,
        force_noise: None,
        steadied: false,
    };
    (orbit, beta_c)
}

fn profile(from: f64, to: f64, flat: bool, v: impl Fn(f64) -> f64) -> Profile {
    let stations: Vec<[f64; 3]> = (0..=200)
        .map(|i| {
            let s = from + (to - from) * f64::from(i) / 200.0;
            [s, v(s), (v(s + 1.0e-5) - v(s - 1.0e-5)) / 2.0e-5]
        })
        .collect();
    Profile::new(&stations, flat)
}

fn hump(height: f64, at: f64) -> impl Fn(f64) -> f64 {
    move |s| height / (s - at).cosh().powi(2)
}

fn on_floor(hill: Hill, across: f64) -> Passage<'static> {
    Passage {
        hill,
        across: Across::Constant(across),
        cuts: &[],
        apart: 0.0,
    }
}

#[test]
fn the_action_of_the_barrier_is_the_one_of_its_potential() {
    let height = 8.0;
    let (orbit, beta_c) = eckart(height);
    let [barrier, width] = orbit.barrier(beta_c);
    assert!((barrier - height).abs() < 1.0e-9 && (width - 1.0).abs() < 1.0e-9);
    let same = profile(-9.0, 9.0, true, hump(height, 0.0));
    let hill = same.hills(height)[0];
    for ratio in [1.2, 1.7, 2.5] {
        let [depth, action] = place(&orbit, ratio, beta_c);
        let expected = 2.0 * PI * ((2.0 * height).sqrt() - (2.0 * (height - depth)).sqrt());
        assert!((action - expected).abs() < 1.0e-3 * expected, "{ratio}");
        let of_hill = same.action(&hill, &Across::Constant(0.0), height - depth);
        assert!((of_hill - expected).abs() < 3.0e-3 * expected, "{ratio}");
    }
}

#[test]
fn a_second_equal_barrier_halves_a_deep_rate() {
    let height = 20.0;
    let (orbit, beta_c) = eckart(height);
    let path = profile(1.0, 20.0, true, |s| {
        hump(height, 0.0)(s) + hump(height, 10.0)(s)
    });
    let hills = path.hills(height);
    assert_eq!(hills.len(), 1);
    let behind = [Behind {
        profile: &path,
        hills: vec![on_floor(hills[0], 3.0)],
    }];
    let terms = Terms {
        ratio: 1.6,
        beta_c,
        top: height + 3.0,
        level: None,
    };
    let found = loss(&orbit, &behind, terms, 0.0).unwrap();
    assert!((found.loss - 2.0_f64.ln()).abs() < 0.03, "{found:?}");
    assert!((found.bar.levels - 0.1).abs() < 1.0e-2, "{found:?}");
    assert!(found.bar.barrier < 0.02 && found.bar.zero_point < 1.0e-12);
    assert!(found.bar.shape > 0.1 && found.bar.shape < 0.8, "{found:?}");
}

#[test]
fn a_rise_without_a_descent_is_no_hill() {
    let height = 5.0;
    let steps = |s: f64| 0.6 * height * (1.0 + (s - 6.0).tanh());
    assert!(profile(0.0, 12.0, true, steps).hills(height).is_empty());
    let wall = |s: f64| (s - 3.0).powi(2);
    assert!(profile(0.0, 8.0, false, wall).hills(height).is_empty());
}

/// Behind the hill the potential is flat above the energy of the orbit. The
/// energies below that level do not get out, and only those above it count.
#[test]
fn a_flat_end_above_the_well_is_the_base_of_the_hill() {
    let height = 5.0;
    let path = profile(0.0, 14.0, true, |s| {
        hump(3.0, 8.0)(s) + (s - 8.0).tanh() + 1.0 - hump(1.0, 4.0)(s)
    });
    let hills = path.hills(height);
    assert_eq!(hills.len(), 1);
    assert!((hills[0].base - 2.0).abs() < 1.0e-3, "{:?}", hills[0]);
}

#[test]
fn a_low_hill_takes_nothing() {
    let height = 12.0;
    let (orbit, beta_c) = eckart(height);
    let path = profile(1.0, 20.0, true, |s| {
        hump(height, 0.0)(s) + hump(0.3 * height, 10.0)(s)
    });
    let behind = [Behind {
        profile: &path,
        hills: path
            .hills(height)
            .into_iter()
            .map(|hill| on_floor(hill, 0.0))
            .collect(),
    }];
    let terms = Terms {
        ratio: 1.5,
        beta_c,
        top: height,
        level: None,
    };
    assert!(rough_loss(&orbit, &behind, terms).unwrap()[0] < 1.0e-3);
}
