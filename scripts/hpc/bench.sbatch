#!/usr/bin/env bash
#SBATCH --job-name=si-bench
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --constraint=scratch-node
#SBATCH --output=logs/%x-%j.out
#
# Time two revisions against each other on the calculations of the
# head-to-head record: si_h2h_host on the H + CH4 surface and on the coupled
# well. Both revisions are built in this job with the same flags, and the runs
# alternate in pairs, so that drift of the node falls on both. A base equal to
# the revision measures the noise of the node. stage.sbatch must have fetched
# both revisions first.
#
#   sbatch bench.sbatch [RUN_ENV [REVISION]]
#
# RUN_ENV defaults to job.env in the directory the job is submitted from;
# job.env.example shows what it holds. The #SBATCH lines suit Snellius: another
# site overrides them on the sbatch command line.
set -euo pipefail

# shellcheck source=scripts/hpc/lib.sh
source "${SLURM_SUBMIT_DIR:-.}/lib.sh"
si_read_config "$@"
CPUS="${SLURM_CPUS_PER_TASK:-1}"
BASE="${SI_BASE_REVISION:?set SI_BASE_REVISION in ${SI_CONFIG_FILE}}"
PAIRS="${SI_BENCH_PAIRS:-10}"

si_load_modules
# XALT wraps the linker and stalls link steps.
export XALT_EXECUTABLE_TRACKING=no
unset LD_PRELOAD
si_cargo_env
export CARGO_NET_OFFLINE=true
export CARGO_BUILD_JOBS="${CPUS}"
export CARGO_TERM_COLOR=never
si_make_workdir
si_link_blas "${SI_WORK_DIR}/blas-shim"

SI_OUT="${SI_WORK_ROOT}/results/${SLURM_JOB_ID:-local}"
mkdir -p "${SI_OUT}"

# Build one arm: its program and the surface library from its own sources.
build_arm() {
  local arm="$1" revision="$2" crate
  si_checkout "${SI_WORK_DIR}/${arm}" "${revision}"
  echo "arm_${arm}         : ${revision} ${SI_SHA}" | tee -a "${SI_OUT}/arms.txt"
  crate="${SI_WORK_DIR}/${arm}/crates/spectral-instanton"
  (cd "${crate}" && CARGO_TARGET_DIR="${SI_WORK_DIR}/target-${arm}" \
    cargo build --release --locked --bin si_h2h_host) > "${SI_OUT}/build-${arm}.log" 2>&1
  python3 "${crate}/cbe-surface/complex_step.py" "${crate}/cbe-surface/pot" \
    "${SI_WORK_DIR}/cbe-${arm}" "${SI_WORK_DIR}/libcbe-${arm}.so" > "${SI_OUT}/surface-${arm}.log" 2>&1
  cp "${SI_WORK_DIR}/target-${arm}/release/si_h2h_host" "${SI_WORK_DIR}/si_h2h_host-${arm}"
  cp "${crate}/testdata/cbe_saddle_x.f64" "${SI_WORK_DIR}/saddle-${arm}.f64"
}
build_arm A "${BASE}"
build_arm B "${SI_REVISION}"
si_provenance | tee "${SI_OUT}/provenance.txt"
sha256sum "${SI_WORK_DIR}"/si_h2h_host-? "${SI_WORK_DIR}"/libcbe-?.so | tee -a "${SI_OUT}/arms.txt"

# The calculation is serial: one core, and a threaded BLAS on one thread.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1
core="$(taskset -cp $$ | sed -E 's/.*: *//; s/[,-].*//')"
echo "pinned_core   : ${core}" | tee -a "${SI_OUT}/provenance.txt"

# Set COMMAND to one run: arm_command ARM ROUTE TEMPERATURE.
arm_command() {
  local arm="$1" route="$2" temperature="$3"
  COMMAND=("${SI_WORK_DIR}/si_h2h_host-${arm}" "${route}" "${temperature}")
  if [[ "${route}" == "cbe" ]]; then
    COMMAND+=("${SI_WORK_DIR}/libcbe-${arm}.so" "${SI_WORK_DIR}/saddle-${arm}.f64")
  fi
}

# Print the output of one run on the pinned core: run_arm ARM ROUTE TEMPERATURE.
run_arm() {
  arm_command "$@"
  taskset -c "${core}" "${COMMAND[@]}" 2>> "${SI_OUT}/stderr-$1.log"
}

# Each line of SI_BENCH_CASES is a route and a temperature in kelvin.
cases="${SI_BENCH_CASES:-$'cbe 300\ncbe 150\ncoupled-cold 150\ncoupled-cold 100'}"
: > "${SI_OUT}/runs.jsonl"
while read -r route temperature; do
  [[ -n "${route}" ]] || continue
  echo "case ${route} ${temperature}"
  # One run of each arm that is not counted fills the caches.
  run_arm A "${route}" "${temperature}" > /dev/null
  run_arm B "${route}" "${temperature}" > /dev/null
  for ((pair = 1; pair <= PAIRS; pair++)); do
    if ((pair % 2)); then order="A B"; else order="B A"; fi
    for arm in ${order}; do
      run_arm "${arm}" "${route}" "${temperature}" | grep '^{' | tail -n 1 \
        | sed -E "s/^\{/{\"arm\":\"${arm}\",\"pair\":${pair},\"order\":\"${order}\",/" >> "${SI_OUT}/runs.jsonl"
    done
  done
  if [[ -n "${SI_PROFILE:-}" ]] && command -v perf > /dev/null 2>&1; then
    for arm in A B; do
      arm_command "${arm}" "${route}" "${temperature}"
      data="${SI_WORK_DIR}/perf-${arm}.data"
      if perf record -q -e cycles:u -o "${data}" -- taskset -c "${core}" "${COMMAND[@]}" \
        > /dev/null 2>> "${SI_OUT}/stderr-${arm}.log"; then
        # awk reads the whole report: a filter that stops early would end
        # the job through the broken pipe.
        perf report -i "${data}" --stdio --sort dso,symbol 2> /dev/null | awk 'NF && ++kept <= 80' \
          > "${SI_OUT}/profile-${arm}-${route}-${temperature}.txt"
      fi
    done
  fi
done <<< "${cases}"

python3 "${SLURM_SUBMIT_DIR:-.}/bench-summary.py" "${SI_OUT}/runs.jsonl" | tee "${SI_OUT}/summary.txt"
echo "utc_end       : $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "${SI_OUT}/provenance.txt"
(cd "${SI_OUT}" && sha256sum -- *.log *.txt *.jsonl > SHA256SUMS)
echo "results       : ${SI_OUT}"
