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
# Build one staged revision offline in node-local scratch and run its tests.
# stage.sbatch must have fetched the revision first.
#
#   sbatch build-test.sbatch [RUN_ENV [REVISION [CRATE [CARGO_TEST_ARGS...]]]]
#
# RUN_ENV defaults to job.env in the directory the job is submitted from;
# job.env.example shows what it holds. CRATE is spectral-instanton (default)
# or generic-pes-rate.
set -euo pipefail

CONFIG_FILE="${1:-job.env}"
if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "run settings not found: ${CONFIG_FILE}" >&2
  exit 2
fi
# shellcheck source=/dev/null
source "${CONFIG_FILE}"
REVISION="${2:-${SI_REVISION:?set SI_REVISION in ${CONFIG_FILE}}}"
CRATE="${3:-${SI_CRATE:-spectral-instanton}}"
if [[ $# -gt 3 ]]; then
  TEST_ARGS=("${@:4}")
else
  read -r -a TEST_ARGS <<< "${SI_TEST_ARGS:-}"
fi

CPUS="${SLURM_CPUS_PER_TASK:-1}"
JOB="${SLURM_JOB_ID:-local}"

module purge
module load "${SI_MODULE_STACK}"
# shellcheck disable=SC2086
module load ${SI_MODULES}

# XALT wraps the linker and stalls link steps.
export XALT_EXECUTABLE_TRACKING=no
unset LD_PRELOAD

mirror="${SI_WORK_ROOT}/src/spectral-instanton.git"
sha="$(git -C "${mirror}" rev-parse --verify "${REVISION}^{commit}")"
tree="${SI_WORK_ROOT}/src/${sha}"
out="${SI_WORK_ROOT}/results/${JOB}"
mkdir -p "${out}"

export CARGO_HOME="${SI_WORK_ROOT}/cargo-home"
export CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR="${TMPDIR:?the job needs a node-local TMPDIR}/target"
export CARGO_BUILD_JOBS="${CPUS}"

# The crate links -llapack -lblas. The stack ships both in one library, under
# its own name, so two links in scratch give the linker the names it asks for.
shim="${TMPDIR}/blas-shim"
mkdir -p "${shim}"
if [[ -f "${EBROOTOPENBLAS:-}/lib/libopenblas.so" ]]; then
  blas="${EBROOTOPENBLAS}/lib/libopenblas.so"
elif [[ -f "${EBROOTFLEXIBLAS:-}/lib/libflexiblas.so" ]]; then
  blas="${EBROOTFLEXIBLAS}/lib/libflexiblas.so"
else
  echo "no OpenBLAS or FlexiBLAS module is loaded" >&2
  exit 2
fi
ln -sf "${blas}" "${shim}/liblapack.so"
ln -sf "${blas}" "${shim}/libblas.so"
RUSTFLAGS="-L native=${shim} -C link-arg=-Wl,-rpath,$(dirname "${blas}")"
if [[ -n "${SI_TARGET_CPU}" ]]; then
  RUSTFLAGS="${RUSTFLAGS} -C target-cpu=${SI_TARGET_CPU}"
fi
export RUSTFLAGS

# The BLAS of the stack follows OMP_NUM_THREADS. The tests thread themselves.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS="${CPUS}"

{
  echo "=== provenance ==="
  echo "utc_start     : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "slurm_job_id  : ${JOB}"
  echo "hostname      : $(hostname)"
  echo "cpu_model     : $(lscpu | sed -n 's/^Model name: *//p')"
  echo "cpus_per_task : ${CPUS}"
  echo "config_file   : ${CONFIG_FILE}"
  echo "git_commit    : ${sha}"
  echo "crate         : ${CRATE}"
  echo "rustc         : $(rustc --version)"
  echo "cargo         : $(cargo --version)"
  echo "blas          : ${blas}"
  echo "rustflags     : ${RUSTFLAGS}"
  echo "modules       : $(module -t list 2>&1 | paste -sd' ')"
} | tee "${out}/provenance.txt"

cd "${tree}/crates/${CRATE}"
rc=0
/usr/bin/time -v -o "${out}/build.time" \
  cargo build --release --locked --all-targets > "${out}/build.log" 2>&1 || rc=$?
echo "build_exit    : ${rc}" | tee -a "${out}/provenance.txt"
if [[ ${rc} -eq 0 ]]; then
  /usr/bin/time -v -o "${out}/test.time" \
    cargo test --release --locked --no-fail-fast "${TEST_ARGS[@]}" > "${out}/test.log" 2>&1 || rc=$?
  echo "test_exit     : ${rc}" | tee -a "${out}/provenance.txt"
  grep -E '^test result:|^test .* (FAILED|failed)$|^failures:$|panicked at' "${out}/test.log" \
    > "${out}/test.summary" || true
  mkdir -p "${out}/bin"
  find "${CARGO_TARGET_DIR}/release" -maxdepth 1 -type f -perm -u+x \
    \( -name 'spectral-instanton' -o -name 'si-*' -o -name 'generic_pes_rate' \) \
    -exec cp -t "${out}/bin" {} +
fi
tail -n 40 "${out}/build.log" > "${out}/build.tail"
(cd "${out}" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "${TMPDIR}/SHA256SUMS"
mv "${TMPDIR}/SHA256SUMS" "${out}/SHA256SUMS"
echo "utc_end       : $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "${out}/provenance.txt"
echo "results       : ${out}"
exit "${rc}"
