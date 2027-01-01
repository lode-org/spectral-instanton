//! Two Hill-route solves that share a process must each return the rate they
//! return alone.
use std::sync::{Arc, Barrier};
use std::thread;

use spectral_instanton::{
    uniform_ln_kappa_refined_with, ColdSystem, Eckart, HillOptions, OrbitOptions, Pes, KB_DEFAULT,
};

struct Solved {
    log_kappa: u64,
    bar: u64,
    products: u64,
    nodes: usize,
    k_count: usize,
}

fn crossover(eckart: &Eckart) -> f64 {
    let mut pes = eckart.clone();
    let mass = eckart.mass;
    let h = 1e-4;
    let plus = pes.evaluate(&[h], 1, 1, 1).gradient.expect("gradient")[0];
    let minus = pes.evaluate(&[-h], 1, 1, 1).gradient.expect("gradient")[0];
    let curvature = (plus - minus) / (2.0 * h) / mass;
    assert!(curvature < 0.0, "the saddle has no unstable mode");
    (-curvature).sqrt() / (2.0 * std::f64::consts::PI * KB_DEFAULT)
}

fn solve(interpolation: bool, target: Option<f64>) -> Solved {
    let eckart = Eckart::from_opacity(12.0, 300.0).expect("eckart");
    let masses = [eckart.mass];
    let x_ts = [0.0];
    let mut pes = eckart.clone();
    let e_ts = pes.evaluate(&x_ts, 1, 1, 0).energy[0];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &x_ts,
        e_ts,
        molecule: false,
        periodic: false,
    };
    let temperature = 0.95 * crossover(&eckart);
    let hill = HillOptions::default()
        .with_interpolation(interpolation)
        .with_ln_kappa_target(target)
        .expect("ln kappa target");
    let rate = uniform_ln_kappa_refined_with(
        &mut pes,
        &system,
        temperature,
        0,
        None,
        &OrbitOptions::default(),
        &hill,
        |_, _| Ok(()),
    )
    .expect("uniform rate");
    Solved {
        log_kappa: rate.log_kappa.to_bits(),
        bar: rate.bar.to_bits(),
        products: rate.products,
        nodes: rate.nodes,
        k_count: rate.k_count,
    }
}

fn solve_after(interpolation: bool, target: Option<f64>, barrier: &Barrier) -> Solved {
    barrier.wait();
    solve(interpolation, target)
}

fn same(left: &Solved, right: &Solved) -> bool {
    left.log_kappa == right.log_kappa
        && left.bar == right.bar
        && left.products == right.products
        && left.nodes == right.nodes
        && left.k_count == right.k_count
}

#[test]
fn an_invalid_ln_kappa_target_is_refused() {
    let error = HillOptions::default()
        .with_ln_kappa_target(Some(f64::NAN))
        .expect_err("nan");
    assert_eq!(
        error.to_string(),
        "the ln kappa target must be finite and positive"
    );
    assert!(HillOptions::default()
        .with_ln_kappa_target(Some(-1.0))
        .is_err());
    assert!(HillOptions::default()
        .with_ln_kappa_target(Some(0.0))
        .is_err());
}

#[test]
fn two_threads_keep_the_hill_route_each_solves_alone() {
    let alone_tuned = solve(true, Some(1.0e-3));
    let alone_plain = solve(false, None);
    eprintln!(
        "alone tuned kappa {:x} bar {:x} products {} nodes {} k {}",
        alone_tuned.log_kappa,
        alone_tuned.bar,
        alone_tuned.products,
        alone_tuned.nodes,
        alone_tuned.k_count
    );
    eprintln!(
        "alone plain kappa {:x} bar {:x} products {} nodes {} k {}",
        alone_plain.log_kappa,
        alone_plain.bar,
        alone_plain.products,
        alone_plain.nodes,
        alone_plain.k_count
    );
    assert!(
        !same(&alone_tuned, &alone_plain),
        "interpolation with a looser target has to disagree before a shared setting can be seen"
    );
    let barrier = Arc::new(Barrier::new(2));
    let left = Arc::clone(&barrier);
    let right = Arc::clone(&barrier);
    let tuned = thread::spawn(move || solve_after(true, Some(1.0e-3), &left));
    let plain = thread::spawn(move || solve_after(false, None, &right));
    let together_tuned = tuned.join().expect("tuned thread");
    let together_plain = plain.join().expect("plain thread");
    assert!(
        same(&together_tuned, &alone_tuned),
        "tuned solve changed when another thread solved"
    );
    assert!(
        same(&together_plain, &alone_plain),
        "plain solve changed when another thread solved"
    );
}
