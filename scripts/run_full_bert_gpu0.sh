#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU_ID="${GPU_ID:-0}"
DENSE_MODEL="${DENSE_MODEL:-bert}"
DENSE_POOLING="${DENSE_POOLING:-auto}"
SPARSE_MODEL="${SPARSE_MODEL:-naver/splade-cocondenser-ensembledistil}"
RERANKER_MODEL="${RERANKER_MODEL:-BAAI/bge-reranker-v2-m3}"
DATASETS="${DATASETS:-nq hotpotqa}"
GENERATORS="${GENERATORS:-qwen llama}"
METHODS="${METHODS:-standard_rag splade_only simple_hybrid umg umgp}"
GRANULARITIES="${GRANULARITIES:-standard 2 4 8 16 32}"
GRANULARITY="${GRANULARITY:-4}"
UMG_GRANULARITIES="${UMG_GRANULARITIES:-2 4 8 16 32}"
TOPK="${TOPK:-5}"
MAX_QUESTIONS="${MAX_QUESTIONS:-}"
CONTEXT_BUDGET_TOKENS="${CONTEXT_BUDGET_TOKENS:-900}"
CACHE_DIR="${CACHE_DIR:-database_cache}"
OUTPUT_BASE="${OUTPUT_BASE:-results/full/bert}"
BUILD_DENSE="${BUILD_DENSE:-0}"
BUILD_SPARSE="${BUILD_SPARSE:-1}"
DENSE_BATCH_SIZE="${DENSE_BATCH_SIZE:-16}"
SPLADE_BATCH_SIZE="${SPLADE_BATCH_SIZE:-4}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
RUN_GLOBAL_REPORT="${RUN_GLOBAL_REPORT:-1}"
DRY_RUN="${DRY_RUN:-0}"

run_cmd() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [ "$DRY_RUN" != "1" ]; then
    "$@"
  fi
}

methods_need_sparse() {
  for method in $METHODS; do
    case "$method" in
      splade_only|simple_hybrid|umg|umgp) return 0 ;;
    esac
  done
  return 1
}

build_sparse_caches() {
  local args=(
    --datasets $DATASETS
    --dense_model "$DENSE_MODEL"
    --dense_pooling "$DENSE_POOLING"
    --sparse_model "$SPARSE_MODEL"
    --granularities $GRANULARITIES
    --cache_dir "$CACHE_DIR"
    --device cuda
    --dense_batch_size "$DENSE_BATCH_SIZE"
    --batch_size "$SPLADE_BATCH_SIZE"
  )
  run_cmd env CUDA_VISIBLE_DEVICES="$GPU_ID" python build_splade_caches.py "${args[@]}"
}

common_eval_args=(
  --dense_model "$DENSE_MODEL"
  --dense_pooling "$DENSE_POOLING"
  --sparse_model "$SPARSE_MODEL"
  --reranker_model "$RERANKER_MODEL"
  --granularity "$GRANULARITY"
  --umg_granularities $UMG_GRANULARITIES
  --topk "$TOPK"
  --context_budget_tokens "$CONTEXT_BUDGET_TOKENS"
  --cache_dir "$CACHE_DIR"
  --device cuda
  --dense_batch_size "$DENSE_BATCH_SIZE"
  --splade_batch_size "$SPLADE_BATCH_SIZE"
)

if [ -n "$MAX_QUESTIONS" ]; then
  common_eval_args+=(--max_questions "$MAX_QUESTIONS")
fi

if [ "$BUILD_DENSE" = "1" ]; then
  common_eval_args+=(--build_dense)
fi

if [ "$BUILD_SPARSE" = "1" ]; then
  common_eval_args+=(--build_sparse)
fi

if [ "$SKIP_EXISTING" = "1" ]; then
  common_eval_args+=(--skip_existing)
fi

if [ "$BUILD_SPARSE" = "1" ] && methods_need_sparse; then
  build_sparse_caches
fi

run_cmd env CUDA_VISIBLE_DEVICES="$GPU_ID" python run_retrieval_eval.py \
  --datasets $DATASETS \
  --methods $METHODS \
  "${common_eval_args[@]}" \
  --output_dir "$OUTPUT_BASE/retrieval"

for dataset in $DATASETS; do
  for generator in $GENERATORS; do
    run_cmd env CUDA_VISIBLE_DEVICES="$GPU_ID" python run_generation_eval.py \
      --dataset "$dataset" \
      --generator "$generator" \
      --methods $METHODS \
      "${common_eval_args[@]}" \
      --retrieval_dir "$OUTPUT_BASE/retrieval" \
      --output_dir "$OUTPUT_BASE/generation"
  done
done

run_cmd python summarize_results.py --input_dir "$OUTPUT_BASE" --output "$OUTPUT_BASE/summary.csv"
run_cmd python make_report.py --input_dir "$OUTPUT_BASE" --output "$OUTPUT_BASE/report.html"
if [ "$RUN_GLOBAL_REPORT" = "1" ]; then
  run_cmd python make_report.py --input_dir results --output results/full_report.html
fi
