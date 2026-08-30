#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU_ID="${GPU_ID:-0}"
SPARSE_MODEL="${SPARSE_MODEL:-naver/splade-cocondenser-ensembledistil}"
TOPK="${TOPK:-5}"
MAX_QUESTIONS="${MAX_QUESTIONS:-}"
CONTEXT_BUDGET_TOKENS="${CONTEXT_BUDGET_TOKENS:-900}"
CACHE_DIR="${CACHE_DIR:-database_cache}"
DATASETS="${DATASETS:-nq hotpotqa}"
GENERATORS="${GENERATORS:-qwen llama}"
DENSE_BATCH_SIZE="${DENSE_BATCH_SIZE:-16}"
SPLADE_BATCH_SIZE="${SPLADE_BATCH_SIZE:-4}"
REPLUG_TEMPERATURE="${REPLUG_TEMPERATURE:-0.1}"
REPLUG_MAX_NEW_TOKENS="${REPLUG_MAX_NEW_TOKENS:-50}"
REPLUG_MAX_INPUT_TOKENS="${REPLUG_MAX_INPUT_TOKENS:-0}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

run_cmd() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [ "$DRY_RUN" != "1" ]; then
    "$@"
  fi
}

contains_word() {
  case " $1 " in
    *" $2 "*) return 0 ;;
    *) return 1 ;;
  esac
}

first_existing_retrieval_dir() {
  local dataset="$1"
  shift
  for dir in "$@"; do
    if [ -f "$dir/${dataset}_standard_rag_retrieval.json" ]; then
      printf '%s\n' "$dir"
      return 0
    fi
  done
  echo "[error] Missing ${dataset}_standard_rag_retrieval.json in: $*" >&2
  return 1
}

run_replug_one() {
  local dense_model="$1"
  local dense_pooling="$2"
  local dataset="$3"
  local generator="$4"
  local output_base="$5"
  local retrieval_dir="$6"

  common_args=(
    --dataset "$dataset"
    --generator "$generator"
    --methods replug
    --dense_model "$dense_model"
    --dense_pooling "$dense_pooling"
    --sparse_model "$SPARSE_MODEL"
    --topk "$TOPK"
    --context_budget_tokens "$CONTEXT_BUDGET_TOKENS"
    --cache_dir "$CACHE_DIR"
    --device cuda
    --dense_batch_size "$DENSE_BATCH_SIZE"
    --splade_batch_size "$SPLADE_BATCH_SIZE"
    --retrieval_dir "$retrieval_dir"
    --replug_temperature "$REPLUG_TEMPERATURE"
    --replug_max_new_tokens "$REPLUG_MAX_NEW_TOKENS"
    --replug_max_input_tokens "$REPLUG_MAX_INPUT_TOKENS"
    --output_dir "$output_base/generation"
  )
  if [ -n "$MAX_QUESTIONS" ]; then
    common_args+=(--max_questions "$MAX_QUESTIONS")
  fi
  if [ "$SKIP_EXISTING" = "1" ]; then
    common_args+=(--skip_existing)
  fi
  if [ "$CONTINUE_ON_ERROR" = "1" ]; then
    common_args+=(--continue_on_error)
  fi

  run_cmd env CUDA_VISIBLE_DEVICES="$GPU_ID" PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" \
    $PYTHON_BIN run_generation_eval.py "${common_args[@]}"
}

run_dense_case() {
  local dense_model="$1"
  local dense_pooling="$2"
  local output_base="$3"
  shift 3
  local retrieval_candidates=("$@")

  for dataset in $DATASETS; do
    local retrieval_dir
    retrieval_dir="$(first_existing_retrieval_dir "$dataset" "${retrieval_candidates[@]}")"
    for generator in $GENERATORS; do
      run_replug_one "$dense_model" "$dense_pooling" "$dataset" "$generator" "$output_base" "$retrieval_dir"
    done
  done
  run_cmd $PYTHON_BIN summarize_results.py --input_dir "$output_base" --output "$output_base/summary.csv"
  run_cmd $PYTHON_BIN make_report.py --method_preset comparison --input_dir "$output_base" --output "$output_base/report.html"
}

run_qwen_case() {
  for dataset in $DATASETS; do
    local output_base
    local retrieval_dir
    if [ "$dataset" = "nq" ]; then
      output_base="${QWEN_NQ_OUTPUT_BASE:-results/comparisons/qwen_nq}"
      retrieval_dir="$(first_existing_retrieval_dir "$dataset" \
        "${QWEN_NQ_RETRIEVAL_DIR:-results/comparisons/qwen_nq/retrieval}" \
        results/full/qwen_nq/retrieval \
        results/full/qwen/retrieval)"
    else
      output_base="${QWEN_HOTPOTQA_OUTPUT_BASE:-results/comparisons/qwen_hotpotqa}"
      retrieval_dir="$(first_existing_retrieval_dir "$dataset" \
        "${QWEN_HOTPOTQA_RETRIEVAL_DIR:-results/comparisons/qwen_hotpotqa/retrieval}" \
        results/full/qwen_hotpotqa/retrieval \
        results/full/qwen/retrieval)"
    fi
    for generator in $GENERATORS; do
      run_replug_one qwen eos "$dataset" "$generator" "$output_base" "$retrieval_dir"
    done
    run_cmd $PYTHON_BIN summarize_results.py --input_dir "$output_base" --output "$output_base/summary.csv"
    run_cmd $PYTHON_BIN make_report.py --method_preset comparison --input_dir "$output_base" --output "$output_base/report.html"
  done
}

if contains_word "${DENSE_CASES:-bert bge-m3 qwen}" "bert"; then
  run_dense_case bert auto "${BERT_OUTPUT_BASE:-results/comparisons/bert}" \
    "${BERT_RETRIEVAL_DIR:-results/comparisons/bert/retrieval}" \
    results/full/bert/retrieval
fi

if contains_word "${DENSE_CASES:-bert bge-m3 qwen}" "bge-m3"; then
  run_dense_case bge-m3 cls "${BGE_OUTPUT_BASE:-results/comparisons/bge-m3}" \
    "${BGE_RETRIEVAL_DIR:-results/comparisons/bge-m3/retrieval}" \
    results/full/bge-m3/retrieval
fi

if contains_word "${DENSE_CASES:-bert bge-m3 qwen}" "qwen"; then
  run_qwen_case
fi

run_cmd $PYTHON_BIN make_report.py --input_dir results --output results/full_report.html
