#!/usr/bin/env bash
#SBATCH --job-name=si-stage
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#
# Fetch the sources and the crates that one revision locks, on a node with
# network access. The build jobs then run offline.
#
#   sbatch stage.sbatch [RUN_ENV [REVISION]]
#
# RUN_ENV defaults to job.env in the directory the job is submitted from;
# job.env.example shows what it holds. The #SBATCH lines suit Snellius: another
# site overrides them on the sbatch command line.
set -euo pipefail

# shellcheck source=scripts/hpc/lib.sh
source "${SLURM_SUBMIT_DIR:-.}/lib.sh"
si_read_config "$@"
si_load_modules
si_cargo_env
si_make_workdir

si_update_mirror
si_checkout "${SI_WORK_DIR}/src"
si_provenance

for crate in spectral-instanton generic-pes-rate; do
  cargo fetch --locked --manifest-path "${SI_WORK_DIR}/src/crates/${crate}/Cargo.toml"
done

echo "staged_commit : ${SI_SHA}"
echo "utc_end       : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
