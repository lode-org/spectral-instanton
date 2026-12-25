#!/usr/bin/env bash
#SBATCH --job-name=si-stage
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#
# Fetch one revision of the sources and the crates it locks, on a node with
# network access. The build jobs then run offline.
#
#   sbatch stage.sbatch SITE_ENV REVISION
set -euo pipefail

CONFIG_FILE="${1:?usage: sbatch stage.sbatch SITE_ENV REVISION}"
REVISION="${2:?usage: sbatch stage.sbatch SITE_ENV REVISION}"
# shellcheck source=/dev/null
source "${CONFIG_FILE}"

echo "=== provenance ==="
echo "utc_start    : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "slurm_job_id : ${SLURM_JOB_ID:-local}"
echo "hostname     : $(hostname)"
echo "config_file  : ${CONFIG_FILE}"
echo "revision     : ${REVISION}"

module purge
module load "${SI_MODULE_STACK}"
# shellcheck disable=SC2086
module load ${SI_MODULES}

export CARGO_HOME="${SI_WORK_ROOT}/cargo-home"
export SSL_CERT_FILE="${SI_CA_BUNDLE}"
export CARGO_HTTP_CAINFO="${SI_CA_BUNDLE}"
mkdir -p "${SI_WORK_ROOT}/src" "${CARGO_HOME}"

mirror="${SI_WORK_ROOT}/src/spectral-instanton.git"
if [[ -d "${mirror}" ]]; then
  git -C "${mirror}" remote update --prune
else
  git clone --mirror "${SI_REMOTE}" "${mirror}"
fi

sha="$(git -C "${mirror}" rev-parse --verify "${REVISION}^{commit}")"
tree="${SI_WORK_ROOT}/src/${sha}"
if [[ ! -d "${tree}" ]]; then
  git -C "${mirror}" worktree add --detach "${tree}" "${sha}"
fi

for crate in spectral-instanton generic-pes-rate; do
  cargo fetch --locked --manifest-path "${tree}/crates/${crate}/Cargo.toml"
done

echo "staged_sha   : ${sha}"
echo "staged_tree  : ${tree}"
echo "rustc        : $(rustc --version)"
echo "cargo        : $(cargo --version)"
echo "utc_end      : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
