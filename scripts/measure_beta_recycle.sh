#!/usr/bin/env bash
# Regenerates docs/measurements/beta-recycle-*.csv and the tables in
# docs/measurements/beta-recycle.md from operation counters only.
#
# Needs rustc 1.91.1 (pinned by crates/spectral-instanton/rust-toolchain.toml),
# gfortran and python3 for the CBE surface, and a linkable BLAS/LAPACK. The
# BLAS in use is recorded from ldd, never chosen here. Run it once per BLAS and
# keep the CSVs of the one you quote; the counters do not depend on it.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
crate="$root/crates/spectral-instanton"
out="$root/docs/measurements"
ablations="$root/scripts/beta_recycle_ablations"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# libcbe flushes a banner to stdout at exit; keep only the CSV rows.
run_example() {
  (cd "$1" && cargo run --release --quiet --example beta_recycle_counts -- "${@:2}" 2>/dev/null) \
    | grep -E '^(surface|proton|cbe),'
}

(cd "$crate" && cargo build --release --quiet --example beta_recycle_counts)
ldd "${CARGO_TARGET_DIR:-$crate/target}/release/examples/beta_recycle_counts" \
  | awk '/blas|lapack/ {print $1, $3}' | sort > "$out/beta-recycle-blas.txt"

run_example "$crate" table > "$out/beta-recycle-counts.csv"
{
  run_example "$crate" proton-deep
  run_example "$crate" cbe-deep | tail -n +2
} > "$out/beta-recycle-refusals.csv"

# Each ablation is a patch of the shipped seeded route, built in a scratch
# copy of the working tree so the shipped code keeps a single path.
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
(cd "$root" && git ls-files -z --cached --others --exclude-standard | xargs -0 cp --parents -t "$scratch")
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$scratch/target}"
: > "$out/beta-recycle-ablation.csv"
header_written=0
for variant in predictor-only recycling-only seed-only; do
  patch -s -p1 -d "$scratch" < "$ablations/$variant.patch"
  rows="$(run_example "$scratch/crates/spectral-instanton" table --ladder-only)"
  if [ "$header_written" -eq 0 ]; then
    printf 'variant,%s\n' "$(printf '%s\n' "$rows" | head -n 1)" >> "$out/beta-recycle-ablation.csv"
    header_written=1
  fi
  printf '%s\n' "$rows" | tail -n +2 | sed "s/^/$variant,/" >> "$out/beta-recycle-ablation.csv"
  patch -s -R -p1 -d "$scratch" < "$ablations/$variant.patch"
done

python3 "$root/scripts/beta_recycle_table.py"
