//! Uniform Eckart rates through the crossover.
//!
//! One row per barrier and `T/Tc`. The barriers are the repository Eckart
//! fixtures: barrier height 1, opacity 12, product asymptote 0 or 1/4
//! (`certify/beyond_rpi_scoreboard.py`, `notes/net-saddle.md`). Exact `ln κ`
//! is not computed here; `scripts/exact_eckart_crossover.py` is the referee.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use spectral_instanton::EckartFamily;

fn cell(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.16e}"),
        None => "refused".to_string(),
    }
}

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &[],
        switches: &[],
        positional: false,
    });
    // Tenths from 0.7 through 1.3, the window asked of this comparison.
    let ratios = (7u32..=13).map(|step| f64::from(step) / 10.0);
    let barriers = [("symmetric", 0.0_f64), ("asymmetric", 0.25)];
    for (name, asymptote) in barriers {
        let family = EckartFamily::new(asymptote, 12.0).unwrap_or_else(|error| {
            eprintln!("uniform crossover refused the {name} barrier: {error}");
            std::process::exit(1);
        });
        for ratio in ratios.clone() {
            let row = family.row(ratio).unwrap_or_else(|error| {
                eprintln!("uniform crossover refused {name} at T/Tc={ratio}: {error}");
                std::process::exit(1);
            });
            println!(
                "row\t{name}\t{ratio:.1}\t{uniform:.16e}\t{instanton}\t{rpi}\t{jet:.16e}\t{action:.16e}",
                uniform = row.uniform_ln_kappa,
                instanton = cell(row.instanton_ln_kappa),
                rpi = cell(row.rpi_pc_ln_kappa),
                jet = row.jet_opening,
                action = row.action_opening,
            );
        }
    }
}
