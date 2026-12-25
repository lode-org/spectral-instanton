//! `si-quantum-eckart` across the crossover temperature.

use std::process::Command;

#[test]
fn rows_above_the_crossover_hold_the_exact_rate_alone() {
    let dir = std::env::temp_dir().join(format!("si-quantum-eckart-hot-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("directory");
    let (summary, samples) = (dir.join("summary.csv"), dir.join("samples.csv"));
    let output = Command::new(env!("CARGO_BIN_EXE_si-quantum-eckart"))
        .args(["--samples", "6", "--temperatures", "750,300,200"])
        .args(["--opacity", "12", "--crossover", "300", "--summary-csv"])
        .arg(&summary)
        .arg("--samples-csv")
        .arg(&samples)
        .output()
        .expect("run");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let table = |path| -> Vec<Vec<String>> {
        std::fs::read_to_string(path)
            .expect("table")
            .lines()
            .map(|line| line.split(',').map(str::to_owned).collect())
            .collect()
    };
    let (rows, each) = (table(&summary), table(&samples));
    std::fs::remove_dir_all(&dir).expect("clean up");
    assert_eq!((rows.len(), each.len()), (4, 19));
    for table in [&rows, &each] {
        assert!(table.iter().all(|row| row.len() == table[0].len()));
    }
    let column = |name: &str| rows[0].iter().position(|head| head == name).expect(name);
    let exact: f64 = rows[1][column("exact_ln_kappa")].parse().expect("number");
    assert!((exact - 0.304_608_100_306_108).abs() < 1.0e-8);
    assert_eq!(rows[1][column("samples")], "6");
    assert_eq!(rows[1][column("threads")], "1");
    for name in ["shooting_ln_kappa", "relative_log_error", "cold_ln_kappa"] {
        assert!(rows[1][column(name)].is_empty() && rows[2][column(name)].is_empty());
        assert!(!rows[3][column(name)].is_empty());
    }
}
