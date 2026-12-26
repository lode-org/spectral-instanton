#!/usr/bin/env bash
#SBATCH --job-name=si-ci
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --constraint=scratch-node
#SBATCH --output=logs/%x-%j.out
#
# Run the cargo steps of a CI workflow on one revision, offline, in the
# scratch of the job. The steps are read from the workflow file of that
# revision, so the job runs what the CI of the revision runs. stage.sbatch
# must have fetched the revision first.
#
#   sbatch ci.sbatch [RUN_ENV [REVISION]]
#
# RUN_ENV defaults to job.env in the directory the job is submitted from;
# job.env.example shows what it holds. The #SBATCH lines suit Snellius: another
# site overrides them on the sbatch command line.
set -euo pipefail

# shellcheck source=scripts/hpc/lib.sh
source "${SLURM_SUBMIT_DIR:-.}/lib.sh"
si_read_config "$@"
CPUS="${SLURM_CPUS_PER_TASK:-1}"

si_load_modules
# XALT wraps the linker and stalls link steps.
export XALT_EXECUTABLE_TRACKING=no
unset LD_PRELOAD
si_cargo_env
export CARGO_NET_OFFLINE=true
export CARGO_BUILD_JOBS="${CPUS}"
export CARGO_TERM_COLOR=never
export RAYON_NUM_THREADS="${CPUS}"
si_make_workdir
SI_SRC="${SI_WORK_DIR}/src"
si_checkout "${SI_SRC}"
si_link_blas "${SI_WORK_DIR}/blas-shim"
# One target directory for every step: a step reuses what an earlier one built.
export CARGO_TARGET_DIR="${SI_WORK_DIR}/target"
export RUNNER_TEMP="${SI_WORK_DIR}/runner-temp"
mkdir -p "${RUNNER_TEMP}"

SI_OUT="${SI_WORK_ROOT}/results/${SLURM_JOB_ID:-local}"
mkdir -p "${SI_OUT}"
si_provenance | tee "${SI_OUT}/provenance.txt"

read -r -a step_args <<< "${SI_CI_ARGS:-}"
python3 "${SLURM_SUBMIT_DIR:-.}/ci-steps.py" "${step_args[@]}" \
  "${SI_SRC}/.github/workflows/${SI_WORKFLOW:-ci.yml}" > "${SI_OUT}/steps.sh"
# shellcheck source=/dev/null
source "${SI_OUT}/steps.sh"

grep -hE '^test result:|^test .* (FAILED|failed)$|panicked at|^error' "${SI_OUT}"/[0-9]*.log \
  > "${SI_OUT}/tests.summary" || true
{
  echo "=== steps: number, exit status, seconds, job, name ==="
  cat "${SI_OUT}/steps.tsv"
  echo "steps_failed  : ${SI_STEPS_FAILED:-0} of ${SI_STEP_COUNT:-0}"
  echo "utc_end       : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} | tee -a "${SI_OUT}/provenance.txt"
(cd "${SI_OUT}" && sha256sum -- *.log *.txt *.tsv steps.sh > SHA256SUMS)
echo "results       : ${SI_OUT}"
[[ ${SI_STEPS_FAILED:-0} -eq 0 ]]
