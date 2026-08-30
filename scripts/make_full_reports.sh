#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

HYBRID_INPUT="${HYBRID_INPUT:-results}"
HYBRID_OUTPUT="${HYBRID_OUTPUT:-results/all_hybrid_report.html}"
COMPARISON_INPUT="${COMPARISON_INPUT:-results/comparisons}"
COMPARISON_OUTPUT="${COMPARISON_OUTPUT:-results/comparisons/report.html}"
ALL_INPUT="${ALL_INPUT:-results}"
ALL_OUTPUT="${ALL_OUTPUT:-results/full_report.html}"
DRY_RUN="${DRY_RUN:-0}"

run_cmd() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [ "$DRY_RUN" != "1" ]; then
    "$@"
  fi
}

run_cmd python make_report.py \
  --method_preset all \
  --group_by_sparse_model \
  --input_dir "$ALL_INPUT" \
  --output "$ALL_OUTPUT"

run_cmd python make_report.py \
  --method_preset hybrid \
  --group_by_sparse_model \
  --input_dir "$HYBRID_INPUT" \
  --output "$HYBRID_OUTPUT"

run_cmd python make_report.py \
  --method_preset comparison \
  --group_by_sparse_model \
  --input_dir "$COMPARISON_INPUT" \
  --output "$COMPARISON_OUTPUT"
