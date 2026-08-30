#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU_ID="${GPU_ID:-1}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
MS_POE_IMPL="${MS_POE_IMPL:-bair_position_hook}"
MS_POE_MIN_PROMPT_TOKENS="${MS_POE_MIN_PROMPT_TOKENS:-8192}"
DRY_RUN="${DRY_RUN:-0}"
COMMON_ENV=(
  COMPARISON_METHODS=ms_poe_fixed
  GENERATION_METHODS=ms_poe_fixed
  RETRIEVAL_METHODS=standard_rag
  RUN_RETRIEVAL=0
  BUILD_SUMMARIES=0
  BUILD_DENSE=0
  SKIP_EXISTING="$SKIP_EXISTING"
  RUN_GLOBAL_REPORT=0
  GPU_ID="$GPU_ID"
  MS_POE_IMPL="$MS_POE_IMPL"
  MS_POE_MIN_PROMPT_TOKENS="$MS_POE_MIN_PROMPT_TOKENS"
)

run_cmd() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [ "$DRY_RUN" != "1" ]; then
    "$@"
  fi
}

run_case() {
  local script="$1"
  local output_base="$2"
  local retrieval_dir="$3"
  shift 3
  env "${COMMON_ENV[@]}" "$@" \
    OUTPUT_BASE="$output_base" \
    RETRIEVAL_DIR="$retrieval_dir" \
    "$script"
}

run_case ./scripts/run_comparison_bert_gpu0.sh \
  results/comparisons/bert \
  results/comparisons/bert/retrieval

run_case ./scripts/run_comparison_bge_m3_gpu1.sh \
  results/comparisons/bge-m3 \
  results/comparisons/bge-m3/retrieval

run_case ./scripts/run_comparison_qwen3_gpu2.sh \
  results/comparisons/qwen_nq \
  results/comparisons/qwen_nq/retrieval \
  DATASETS=nq

run_case ./scripts/run_comparison_qwen3_gpu2.sh \
  results/comparisons/qwen_hotpotqa \
  results/comparisons/qwen_hotpotqa/retrieval \
  DATASETS=hotpotqa

run_cmd python make_report.py --input_dir results --output results/full_report.html
