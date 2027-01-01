//! One CPMD energy and force on one .con frame through rgpot's engine library.
//!
//! ```text
//! mpirun -np 32 si-cpmd-point --engine libcpmd_engine.so --params asin_tls.params.bin \
//!     --frame geom.con --out result.txt
//! ```
//! The result file holds the energy in eV and one force row per atom in
//! eV/Angstrom, written atomically. Every rank runs this program and the
//! engine call is the collective; rank 0 alone writes the file. A `--frame`
//! ending in `.list` holds several ``geometry result`` pairs, evaluated in
//! order on one engine so each SCF starts from the previous point's orbitals.
#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

#[path = "common/cpmd.rs"]
mod cpmd;

use std::path::PathBuf;
use std::time::Instant;

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

/// MPI rank from the launcher's environment; 0 when none is set.
fn mpi_rank() -> usize {
    [
        "OMPI_COMM_WORLD_RANK",
        "PMIX_RANK",
        "PMI_RANK",
        "SLURM_PROCID",
    ]
    .iter()
    .find_map(|k| std::env::var(k).ok().and_then(|v| v.parse().ok()))
    .unwrap_or(0)
}

fn main() {
    spectral_instanton::flags::check_or_exit(spectral_instanton::flags::Accepted {
        valued: &["--engine", "--frame", "--out", "--params"],
        switches: &[],
        positional: false,
    });
    let engine = PathBuf::from(arg("--engine").expect("--engine"));
    let params = PathBuf::from(arg("--params").expect("--params"));
    let frame_arg = arg("--frame").expect("--frame");
    // A `.list` frame names one "<geometry.con> <result.txt>" pair per line:
    // the points are evaluated in order on one engine, so each SCF starts from
    // the orbitals of the point before it. A point whose result already
    // exists is skipped, so a resubmitted task picks up where it stopped.
    let jobs: Vec<(PathBuf, PathBuf)> = if frame_arg.ends_with(".list") {
        std::fs::read_to_string(&frame_arg)
            .unwrap_or_else(|e| panic!("{frame_arg}: {e}"))
            .lines()
            .filter_map(|l| {
                let mut w = l.split_whitespace();
                Some((PathBuf::from(w.next()?), PathBuf::from(w.next()?)))
            })
            .collect()
    } else {
        vec![(
            PathBuf::from(&frame_arg),
            PathBuf::from(arg("--out").expect("--out")),
        )]
    };
    let rank0 = mpi_rank() == 0;
    let mut eng = cpmd::CpmdEngine::open(&engine, &params);
    for (geom, out) in jobs {
        // Every rank sees the same files, so every rank skips the same points.
        if jobs_done(&out) {
            continue;
        }
        let frame = con_or_exit(cpmd::read_con(&geom));
        let t0 = Instant::now();
        let (energy, forces) = con_or_exit(eng.force(&frame));
        if rank0 {
            cpmd::write_point_result(&out, energy, &forces);
            let fmax = forces.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            eprintln!(
                "{}: energy_ev={energy:.9} fmax_ev_a={fmax:.4e} wall_s={:.1}",
                geom.display(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
}

fn con_or_exit<T>(result: Result<T, cpmd::ConError>) -> T {
    result.unwrap_or_else(|error| {
        eprintln!("CON error: {error}");
        std::process::exit(2);
    })
}

/// A result file that exists and is not empty.
fn jobs_done(out: &PathBuf) -> bool {
    std::fs::metadata(out).map(|m| m.len() > 0).unwrap_or(false)
}
