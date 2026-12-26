#!/usr/bin/env bash
#SBATCH --job-name=si-tests-at
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --constraint=scratch-node
#SBATCH --output=logs/%x-%j.out
#
# Run named tests at several revisions on one node, offline, and keep what
# each run printed. The same tests on the same machine at every revision tell
# a change of the code from a difference of the machine.
# The settings can also name one run of the spectral-instanton program, whose
# report is kept for each revision. stage.sbatch must have fetched the
# revisions first.
#
#   sbatch tests-at.sbatch [RUN_ENV]
#
# RUN_ENV defaults to job.env in the directory the job is submitted from;
# job.env.example shows what it holds. The #SBATCH lines suit Snellius: another
# site overrides them on the sbatch command line.
set -euo pipefail

# shellcheck source=scripts/hpc/lib.sh
source "${SLURM_SUBMIT_DIR:-.}/lib.sh"
si_read_config "$@"
: "${SI_PROBE_REVISIONS:?SI_PROBE_REVISIONS names the revisions}"
: "${SI_PROBE_TESTS:?SI_PROBE_TESTS names the tests}"
CPUS="${SLURM_CPUS_PER_TASK:-1}"

si_load_modules
# XALT wraps the linker and stalls link steps.
export XALT_EXECUTABLE_TRACKING=no
unset LD_PRELOAD
si_cargo_env
export CARGO_NET_OFFLINE=true
export CARGO_TERM_COLOR=never
export RAYON_NUM_THREADS="${CPUS}"
# The CI workflow sets both to one.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
si_make_workdir
si_link_blas "${SI_WORK_DIR}/blas-shim"
# The revisions share one target directory, so the dependencies build once.
export CARGO_TARGET_DIR="${SI_WORK_DIR}/target"

SI_OUT="${SI_WORK_ROOT}/results/${SLURM_JOB_ID:-local}"
mkdir -p "${SI_OUT}"
read -r -a revisions <<< "${SI_PROBE_REVISIONS}"
read -r -a tests <<< "${SI_PROBE_TESTS}"
features=()
if [[ -n "${SI_PROBE_FEATURES:-}" ]]; then
  features=(--features "${SI_PROBE_FEATURES}")
fi
read -r -a targets <<< "${SI_PROBE_TARGETS:---lib}"
read -r -a run_args <<< "${SI_PROBE_RUN:-}"

printf 'number\trevision\tcommit\texit\tseconds\trun_exit\n' > "${SI_OUT}/revisions.tsv"
failed=0
number=0
for revision in "${revisions[@]}"; do
  number=$((number + 1))
  si_checkout "${SI_WORK_DIR}/src-${number}" "${revision}"
  if [[ ${number} -eq 1 ]]; then
    SI_SRC="${SI_WORK_DIR}/src-${number}"
    si_provenance | tee "${SI_OUT}/provenance.txt"
  fi
  log="${SI_OUT}/${number}-${SI_SHA:0:8}.log"
  start=${SECONDS}
  status=0
  # Bash ignores errexit in a group before `||`, so each step has its own exit.
  (
    cd "${SI_WORK_DIR}/src-${number}/crates/spectral-instanton" || exit
    if [[ -n "${SI_PROBE_PREPARE:-}" ]]; then
      "${SI_PROBE_PREPARE}" || exit
    fi
    cargo test --release --locked --no-fail-fast "${features[@]}" "${targets[@]}" -- \
      "${tests[@]}" --nocapture --test-threads 1
  ) > "${log}" 2>&1 || status=$?
  run_status="-"
  if [[ ${#run_args[@]} -gt 0 ]]; then
    run_status=0
    (
      cd "${SI_WORK_DIR}/src-${number}/crates/spectral-instanton" || exit
      # The example configurations of the H + CH4 surface name this file.
      if [[ "${SI_PROBE_FEATURES:-}" == *cbe-surface* ]]; then
        mkdir -p ../../build || exit
        python3 cbe-surface/complex_step.py cbe-surface/pot \
          "${SI_WORK_DIR}/cbe-${number}" ../../build/libcbe.so >&2 || exit
      fi
      cargo run --release --locked "${features[@]}" --bin spectral-instanton -- "${run_args[@]}"
    ) > "${SI_OUT}/${number}-${SI_SHA:0:8}.report" 2> "${SI_OUT}/${number}-${SI_SHA:0:8}.run.log" \
      || run_status=$?
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${number}" "${revision}" "${SI_SHA}" "${status}" \
    "$((SECONDS - start))" "${run_status}" >> "${SI_OUT}/revisions.tsv"
  if [[ ${status} -ne 0 || ! "${run_status}" =~ ^(-|0)$ ]]; then
    failed=$((failed + 1))
  fi
  echo "=== ${revision} ${SI_SHA:0:8}: tests exit ${status}, program exit ${run_status} ==="
  grep -E '^test .* \.\.\. |^test result:|panicked at|^error' "${log}" || true
done

(cd "${SI_OUT}" && sha256sum -- [0-9]*-* revisions.tsv provenance.txt > SHA256SUMS)
echo "revisions     : ${number}, with a failing run: ${failed}"
echo "results       : ${SI_OUT}"
echo "utc_end       : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
[[ ${failed} -eq 0 ]]
