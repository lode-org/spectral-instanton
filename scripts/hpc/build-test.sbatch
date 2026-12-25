#!/usr/bin/env bash
#SBATCH --job-name=si-build-test
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --constraint=scratch-node
#SBATCH --output=logs/%x-%j.out
#
# Build one revision offline in the scratch of the job and run its tests, as
# the CI does. stage.sbatch must have fetched the revision first.
#
#   sbatch build-test.sbatch [RUN_ENV [REVISION [CRATE [CARGO_TEST_ARGS...]]]]
#
# RUN_ENV defaults to job.env in the directory the job is submitted from;
# job.env.example shows what it holds. CRATE is spectral-instanton (default)
# or generic-pes-rate. The #SBATCH lines suit Snellius: another site overrides
# them on the sbatch command line.
set -euo pipefail

# shellcheck source=scripts/hpc/lib.sh
source "${SLURM_SUBMIT_DIR:-.}/lib.sh"
si_read_config "$@"
CRATE="${3:-${SI_CRATE:-spectral-instanton}}"
if [[ $# -gt 3 ]]; then
  TEST_ARGS=("${@:4}")
else
  read -r -a TEST_ARGS <<< "${SI_TEST_ARGS:-}"
fi
CPUS="${SLURM_CPUS_PER_TASK:-1}"

si_load_modules
# XALT wraps the linker and stalls link steps.
export XALT_EXECUTABLE_TRACKING=no
unset LD_PRELOAD
si_cargo_env
export CARGO_NET_OFFLINE=true
export CARGO_BUILD_JOBS="${CPUS}"
si_make_workdir
si_checkout "${SI_WORK_DIR}/src"
si_link_blas "${SI_WORK_DIR}/blas-shim"
export CARGO_TARGET_DIR="${SI_WORK_DIR}/target"

# The calculation is serial: a threaded BLAS stays on one thread. The test
# harness runs one test per core.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS="${CPUS}"

out="${SI_WORK_ROOT}/results/${SLURM_JOB_ID:-local}"
mkdir -p "${out}"
{
  si_provenance
  echo "crate         : ${CRATE}"
  echo "test_args     : ${TEST_ARGS[*]}"
} | tee "${out}/provenance.txt"

cd "${SI_WORK_DIR}/src/crates/${CRATE}"
rc=0
si_timed "${out}/build.time" \
  cargo build --release --locked --all-targets > "${out}/build.log" 2>&1 || rc=$?
echo "build_exit    : ${rc}" | tee -a "${out}/provenance.txt"
if [[ ${rc} -eq 0 ]]; then
  si_timed "${out}/test.time" \
    cargo test --release --locked --no-fail-fast "${TEST_ARGS[@]}" > "${out}/test.log" 2>&1 || rc=$?
  echo "test_exit     : ${rc}" | tee -a "${out}/provenance.txt"
  grep -E '^ +Running |^test result:|^test .* (FAILED|failed)$|^failures:$|panicked at' \
    "${out}/test.log" > "${out}/test.summary" || true
fi
echo "utc_end       : $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "${out}/provenance.txt"
(cd "${out}" && sha256sum -- *.log *.txt > SHA256SUMS)
echo "results       : ${out}"
exit "${rc}"
