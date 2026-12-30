#!/usr/bin/env bash
#SBATCH --job-name=si-deny
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#
# Check the dependencies of a revision against its cargo-deny policy.
# cargo-deny reads the advisory database from the network, so the check runs
# on the partition of stage.sbatch and not in ci.sbatch.
#
#   sbatch deny.sbatch [RUN_ENV [REVISION]]
#
# The workflow SI_DENY_WORKFLOW of the revision owns the release of
# cargo-deny and the commands. The job keeps the release that the workflow
# downloads under SI_WORK_ROOT/tools and runs the cargo steps of the workflow
# job SI_DENY_JOB.
set -euo pipefail

# shellcheck source=scripts/hpc/lib.sh
source "${SLURM_SUBMIT_DIR:-.}/lib.sh"
si_read_config "$@"
si_load_modules
si_cargo_env
export CARGO_TERM_COLOR=never
si_make_workdir
si_update_mirror
SI_SRC="${SI_WORK_DIR}/src"
si_checkout "${SI_SRC}"

SI_OUT="${SI_WORK_ROOT}/results/${SLURM_JOB_ID:-local}"
mkdir -p "${SI_OUT}"
si_provenance | tee "${SI_OUT}/provenance.txt"

workflow="${SI_SRC}/.github/workflows/${SI_DENY_WORKFLOW:-checks.yml}"
release='https://github\.com/EmbarkStudios/cargo-deny/releases/download/[^[:space:]]+\.tar\.gz'
url="$(grep -m 1 -oE "${release}" "${workflow}" || true)"
if [[ -z "${url}" ]]; then
  echo "${workflow##*/} downloads no release of cargo-deny" >&2
  exit 2
fi
archive="${url##*/}"
tool="${SI_WORK_ROOT}/tools/${archive%.tar.gz}"
if [[ ! -x "${tool}/cargo-deny" ]]; then
  curl -fsSL -o "${SI_WORK_DIR}/${archive}" "${url}"
  curl -fsSL -o "${SI_WORK_DIR}/${archive}.sha256" "${url}.sha256"
  digest="$(cut -d ' ' -f 1 "${SI_WORK_DIR}/${archive}.sha256")"
  echo "${digest}  ${SI_WORK_DIR}/${archive}" | sha256sum --check --quiet -
  mkdir -p "${SI_WORK_ROOT}/tools"
  tar -xzf "${SI_WORK_DIR}/${archive}" -C "${SI_WORK_ROOT}/tools"
fi
export PATH="${tool}:${PATH}"
echo "cargo_deny    : $(cargo deny --version)" | tee -a "${SI_OUT}/provenance.txt"

python3 "${SLURM_SUBMIT_DIR:-.}/ci-steps.py" --job "${SI_DENY_JOB:-deny}" "${workflow}" \
  > "${SI_OUT}/steps.sh"
# shellcheck source=/dev/null
source "${SI_OUT}/steps.sh"
si_steps_report
