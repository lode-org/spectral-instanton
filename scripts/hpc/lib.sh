# shellcheck shell=bash
# Steps that the job scripts in this directory share. A job script sources
# this file from the directory it was submitted from.

# Read the settings of a run: si_read_config [RUN_ENV [REVISION]].
si_read_config() {
  SI_CONFIG_FILE="${1:-job.env}"
  if [[ ! -f "${SI_CONFIG_FILE}" ]]; then
    echo "run settings not found: ${SI_CONFIG_FILE}" >&2
    return 2
  fi
  # shellcheck source=/dev/null
  source "${SI_CONFIG_FILE}"
  SI_REVISION="${2:-${SI_REVISION:?set SI_REVISION in ${SI_CONFIG_FILE}}}"
  local name="${SI_REMOTE##*/}"
  SI_MIRROR="${SI_WORK_ROOT}/src/${name%.git}.git"
}

# Load the modules of the site file and nothing else.
si_load_modules() {
  local modules
  if command -v module > /dev/null 2>&1; then
    module purge
  fi
  if [[ -n "${SI_MODULE_INIT:-}" ]]; then
    set +u
    # shellcheck source=/dev/null
    source "${SI_MODULE_INIT}"
    set -u
  fi
  # The stack is loaded alone, so that MODULEPATH holds its modules before
  # the next line asks for them.
  if [[ -n "${SI_MODULE_STACK:-}" ]]; then
    module load "${SI_MODULE_STACK}"
  fi
  read -r -a modules <<< "${SI_MODULES}"
  module load "${modules[@]}"
}

# Keep the crate cache of every job of a site in one place, and let as many
# compilers run at once as the site allows.
si_cargo_env() {
  export CARGO_HOME="${SI_WORK_ROOT}/cargo-home"
  mkdir -p "${CARGO_HOME}"
  export CARGO_BUILD_JOBS="${SI_BUILD_JOBS:-${SLURM_CPUS_PER_TASK:-1}}"
  # A dependency from a git repository is fetched with the git command, which
  # follows the git settings of the site. The client inside cargo does not.
  export CARGO_NET_GIT_FETCH_WITH_CLI=true
  if [[ -n "${SI_CA_BUNDLE:-}" ]]; then
    export SSL_CERT_FILE="${SI_CA_BUNDLE}"
    export CARGO_HTTP_CAINFO="${SI_CA_BUNDLE}"
    export GIT_SSL_CAINFO="${SI_CA_BUNDLE}"
  fi
}

# Make a directory in the scratch of the job and remove it when the job ends.
si_make_workdir() {
  SI_WORK_DIR="$(mktemp -d "${TMPDIR:?the job needs TMPDIR}/si-${SLURM_JOB_ID:-local}-XXXXXX")"
  trap 'rm -rf "${SI_WORK_DIR}"' EXIT
}

# Fetch every branch and tag of the remote. Needs network access. Jobs that
# fetch at the same time take turns: a second fetch into one mirror fails on
# the references that the first one has locked.
si_update_mirror() {
  mkdir -p "$(dirname "${SI_MIRROR}")"
  (
    flock 9
    if [[ -d "${SI_MIRROR}" ]]; then
      git -C "${SI_MIRROR}" remote update --prune
    else
      git clone --mirror "${SI_REMOTE}" "${SI_MIRROR}"
    fi
  ) 9> "${SI_MIRROR}.lock"
}

# Check a revision out of the mirror: si_checkout DIR [REVISION]. The commit
# is left in SI_SHA.
si_checkout() {
  local dir="$1" revision="${2:-${SI_REVISION}}"
  SI_SHA="$(git -C "${SI_MIRROR}" rev-parse --verify "${revision}^{commit}")"
  git clone --quiet --shared --no-checkout "${SI_MIRROR}" "${dir}"
  git -C "${dir}" checkout --quiet --detach "${SI_SHA}"
}

# The crate links -llapack -lblas. A module stack ships both in one library
# under its own name: two links in SHIM_DIR give the linker the names it asks
# for, and a run path lets the program find the library with no
# LD_LIBRARY_PATH. Without such a module the linker searches its own paths.
si_link_blas() {
  local shim="$1"
  SI_BLAS="system"
  RUSTFLAGS=""
  if [[ -n "${EBROOTOPENBLAS:-}" && -f "${EBROOTOPENBLAS}/lib/libopenblas.so" ]]; then
    SI_BLAS="${EBROOTOPENBLAS}/lib/libopenblas.so"
  elif [[ -n "${EBROOTFLEXIBLAS:-}" && -f "${EBROOTFLEXIBLAS}/lib/libflexiblas.so" ]]; then
    SI_BLAS="${EBROOTFLEXIBLAS}/lib/libflexiblas.so"
  fi
  if [[ "${SI_BLAS}" != "system" ]]; then
    mkdir -p "${shim}"
    ln -sf "${SI_BLAS}" "${shim}/liblapack.so"
    ln -sf "${SI_BLAS}" "${shim}/libblas.so"
    RUSTFLAGS="-L native=${shim} -C link-arg=-Wl,-rpath,$(dirname "${SI_BLAS}")"
  fi
  if [[ -n "${SI_TARGET_CPU:-}" ]]; then
    RUSTFLAGS="${RUSTFLAGS} -C target-cpu=${SI_TARGET_CPU}"
  fi
  # rustdoc links the documentation tests and does not read RUSTFLAGS.
  RUSTDOCFLAGS="${RUSTFLAGS}"
  export RUSTFLAGS RUSTDOCFLAGS
}

# Print where and with what a job runs. The environment is not dumped: it can
# hold secrets.
si_provenance() {
  echo "=== provenance ==="
  echo "utc_start     : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "slurm_job_id  : ${SLURM_JOB_ID:-local}"
  echo "hostname      : $(hostname)"
  echo "cpu_model     : $(lscpu | sed -n 's/^Model name: *//p')"
  echo "cpus_per_task : ${SLURM_CPUS_PER_TASK:-1}"
  echo "config_file   : ${SI_CONFIG_FILE}"
  echo "revision      : ${SI_REVISION}"
  echo "git_commit    : ${SI_SHA:-unresolved}"
  echo "rustc         : $(rustc --version)"
  echo "cargo         : $(cargo --version)"
  echo "blas          : ${SI_BLAS:-unset}"
  echo "rustflags     : ${RUSTFLAGS:-}"
  echo "modules       : $(module -t list 2>&1 | paste -sd' ')"
}

# Run one step of a workflow as its runner does: si_step JOB NAME DIRECTORY,
# with the script of the step on standard input. The output goes to a
# numbered log in SI_OUT, and steps.tsv there gets one row with the exit
# status and the seconds. A failed step does not stop the steps after it.
si_step() {
  local job="$1" name="$2" dir="$3" rc=0 start="${SECONDS}" number script
  SI_STEP_COUNT=$((${SI_STEP_COUNT:-0} + 1))
  printf -v number '%02d' "${SI_STEP_COUNT}"
  script="${SI_WORK_DIR}/step-${number}.sh"
  cat > "${script}"
  echo "step ${number}: ${job} / ${name}"
  (cd "${SI_SRC}/${dir}" && bash --noprofile --norc -eo pipefail "${script}") \
    > "${SI_OUT}/${number}.log" 2>&1 || rc=$?
  printf '%s\t%s\t%s\t%s\t%s\n' "${number}" "${rc}" "$((SECONDS - start))" "${job}" "${name}" \
    >> "${SI_OUT}/steps.tsv"
  if [[ ${rc} -ne 0 ]]; then
    SI_STEPS_FAILED=$((${SI_STEPS_FAILED:-0} + 1))
  fi
}

# Close a run of steps: add their table to provenance.txt in SI_OUT, write
# the checksums of the results, and fail when a step failed.
si_steps_report() {
  {
    echo "=== steps: number, exit status, seconds, job, name ==="
    cat "${SI_OUT}/steps.tsv"
    echo "steps_failed  : ${SI_STEPS_FAILED:-0} of ${SI_STEP_COUNT:-0}"
    echo "utc_end       : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } | tee -a "${SI_OUT}/provenance.txt"
  (cd "${SI_OUT}" && find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%P\0' \
    | sort -z | xargs -0 sha256sum -- > SHA256SUMS)
  echo "results       : ${SI_OUT}"
  [[ ${SI_STEPS_FAILED:-0} -eq 0 ]]
}
