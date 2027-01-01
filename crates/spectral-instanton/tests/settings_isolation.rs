//! Two amplitude searches that share a process must each return the amplitude
//! they return alone.
use std::sync::{Arc, Barrier};
use std::thread;

use spectral_instanton::{bracket_amplitude, AmplitudeRoot, CallCounter, DoubleWell, OrbitOptions};

fn amplitude(root: AmplitudeRoot) -> f64 {
    let options = OrbitOptions {
        amplitude_root: root,
        ..OrbitOptions::default()
    };
    let mut pes = DoubleWell::new(1.0);
    let mut counter = CallCounter::default();
    bracket_amplitude(
        &[0.0],
        &[1.0],
        &[1.0],
        40.0,
        -0.16,
        &mut pes,
        &mut counter,
        1.0e-10,
        &options,
    )
    .expect("amplitude")
}

fn amplitude_after(root: AmplitudeRoot, barrier: &Barrier) -> f64 {
    let options = OrbitOptions {
        amplitude_root: root,
        ..OrbitOptions::default()
    };
    barrier.wait();
    let mut pes = DoubleWell::new(1.0);
    let mut counter = CallCounter::default();
    bracket_amplitude(
        &[0.0],
        &[1.0],
        &[1.0],
        40.0,
        -0.16,
        &mut pes,
        &mut counter,
        1.0e-10,
        &options,
    )
    .expect("amplitude")
}

#[test]
fn two_threads_keep_the_amplitude_each_finds_alone() {
    let alone_bisection = amplitude(AmplitudeRoot::Bisection);
    let alone_secant = amplitude(AmplitudeRoot::Secant);
    eprintln!("alone bisection {alone_bisection:.16e}");
    eprintln!("alone secant {alone_secant:.16e}");
    assert_ne!(
        alone_bisection.to_bits(),
        alone_secant.to_bits(),
        "the two root finders have to disagree before a shared setting can be seen"
    );
    let barrier = Arc::new(Barrier::new(2));
    let left = Arc::clone(&barrier);
    let right = Arc::clone(&barrier);
    let bisection = thread::spawn(move || amplitude_after(AmplitudeRoot::Bisection, &left));
    let secant = thread::spawn(move || amplitude_after(AmplitudeRoot::Secant, &right));
    let together_bisection = bisection.join().expect("bisection thread");
    let together_secant = secant.join().expect("secant thread");
    eprintln!("together bisection {together_bisection:.16e}");
    eprintln!("together secant {together_secant:.16e}");
    assert_eq!(together_bisection.to_bits(), alone_bisection.to_bits());
    assert_eq!(together_secant.to_bits(), alone_secant.to_bits());
}
