#!/usr/bin/env bash
#SBATCH --job-name=si-stage
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#
# Fetch the sources and the crates that a revision locks, on a node with
# network access. The other jobs then run offline. The base revision of a
# benchmark and the revisions of tests-at.sbatch are fetched as well when the
# run settings name them.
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
read -r -a revisions <<< "${SI_REVISION} ${SI_BASE_REVISION:-} ${SI_PROBE_REVISIONS:-}"
default_manifests="crates/spectral-instanton/Cargo.toml crates/generic-pes-rate/Cargo.toml"
read -r -a manifests <<< "${SI_MANIFESTS:-${default_manifests}}"
count=0
for revision in "${revisions[@]}"; do
  count=$((count + 1))
  si_checkout "${SI_WORK_DIR}/src-${count}" "${revision}"
  if [[ ${count} -eq 1 ]]; then
    si_provenance
  fi
  for manifest in "${manifests[@]}"; do
    cargo fetch --locked --manifest-path "${SI_WORK_DIR}/src-${count}/${manifest}"
  done
  echo "staged_commit : ${revision} ${SI_SHA}"
done
echo "utc_end       : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
