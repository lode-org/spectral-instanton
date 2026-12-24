//! The formulas that used to live next to the callers, against the certified
//! functions that replace them.
use rgsafemath_core::{log_sinh_positive, sinhc_pair_certified, two_sum};

fn series_sinhc(x: f64) -> f64 {
    if x.abs() >= 1.0 {
        return x.sinh() / x;
    }
    let (mut term, mut sum, x2) = (1.0, 1.0, x * x);
    let mut k = 1.0;
    loop {
        term *= x2 / ((2.0 * k) * (2.0 * k + 1.0));
        sum += term;
        if term <= f64::EPSILON * sum {
            return sum;
        }
        k += 1.0;
    }
}

fn series_sinhc_pair(h: f64) -> (f64, f64) {
    let h2 = h * h;
    let mut value = 1.0_f64;
    let mut slope = 0.0_f64;
    let mut e = 1.0_f64 / 6.0;
    let mut n = 1.0_f64;
    loop {
        let term = e * h2;
        let slope_term = 2.0 * n * e;
        let settled = term <= f64::EPSILON * value && slope_term <= f64::EPSILON * slope;
        value += term;
        slope += slope_term;
        if settled {
            return (value, slope);
        }
        n += 1.0;
        e *= h2 / ((2.0 * n) * (2.0 * n + 1.0));
    }
}

fn direct_ln_sinh(x: f64) -> f64 {
    x + (-(-2.0 * x).exp_m1()).ln() - std::f64::consts::LN_2
}

fn direct_log_two_sinh(x: f64) -> f64 {
    x + (-(-2.0 * x).exp_m1()).ln()
}

fn kahan_direct(terms: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut corr = 0.0;
    for &term in terms {
        let adjusted = term - corr;
        let next = sum + adjusted;
        corr = (next - sum) - adjusted;
        sum = next;
    }
    sum
}

fn kahan_two_sum(terms: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut corr = 0.0;
    for &term in terms {
        let adjusted = term - corr;
        let (next, err) = two_sum(sum, adjusted);
        corr = -err;
        sum = next;
    }
    sum
}

fn relative(left: f64, right: f64) -> f64 {
    let gap = (left - right).abs();
    let scale = left.abs().max(right.abs());
    if scale == 0.0 {
        gap
    } else {
        gap / scale
    }
}

#[test]
fn certified_replacements_match_the_formulas_they_replace() {
    let mut worst_sinhc = 0.0_f64;
    let mut worst_pair = 0.0_f64;
    let mut worst_ln = 0.0_f64;
    let mut worst_two = 0.0_f64;
    for i in 1..40 {
        let x = i as f64 / 20.0;
        let local = series_sinhc(x);
        let certified = sinhc_pair_certified(x).0;
        worst_sinhc = worst_sinhc.max(relative(local, certified));
        if x < 2.0 {
            let (a, b) = series_sinhc_pair(x);
            let (c, d) = sinhc_pair_certified(x);
            worst_pair = worst_pair.max(relative(a, c).max(relative(b, d)));
        }
        let ln_local = direct_ln_sinh(x);
        let ln_certified = log_sinh_positive(x);
        worst_ln = worst_ln.max(relative(ln_local, ln_certified));
        let two_local = direct_log_two_sinh(x);
        let two_certified = log_sinh_positive(x) + std::f64::consts::LN_2;
        worst_two = worst_two.max(relative(two_local, two_certified));
    }
    let terms: Vec<f64> = (0..50)
        .map(|i| {
            let x = i as f64;
            (0.1 * x).sin() + 1.0e-16 * (3.0 * x).cos()
        })
        .collect();
    let direct = kahan_direct(&terms);
    let compensated = kahan_two_sum(&terms);
    let worst_kahan = relative(direct, compensated);
    eprintln!("worst sinhc {worst_sinhc:.16e}");
    eprintln!("worst sinhc pair {worst_pair:.16e}");
    eprintln!("worst ln sinh {worst_ln:.16e}");
    eprintln!("worst ln two sinh {worst_two:.16e}");
    eprintln!("worst kahan {worst_kahan:.16e}");
    eprintln!("kahan direct {direct:.16e}");
    eprintln!("kahan two_sum {compensated:.16e}");
    // Measured by `cargo test --locked --test certified_parity` before this pin.
    assert_eq!(worst_sinhc, 4.0503481742791297e-16);
    assert_eq!(worst_pair, 4.486565421984018e-16);
    assert_eq!(worst_ln, 5.847504357999854e-16);
    assert_eq!(worst_two, 1.3432872723018625e-15);
    assert_eq!(direct.to_bits(), compensated.to_bits());
}
