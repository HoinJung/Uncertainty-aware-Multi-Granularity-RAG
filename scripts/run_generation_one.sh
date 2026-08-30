#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU_ID="${GPU_ID:-0}"
DATASET="${DATASET:-nq}"
GENERATOR="${GENERATOR:-qwen}"
DENSE_MODEL="${DENSE_MODEL:-bge-m3}"
DENSE_POOLING="${DENSE_POOLING:-cls}"
SPARSE_MODEL="${SPARSE_MODEL:-naver/splade-cocondenser-ensembledistil}"
METHODS="${METHODS:-standard_rag splade_only simple_hybrid umg umgp}"
GRANULARITY="${GRANULARITY:-4}"
UMG_GRANULARITIES="${UMG_GRANULARITIES:-2 4 8 16 32}"
TOPK="${TOPK:-5}"
MAX_QUESTIONS="${MAX_QUESTIONS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-results/generation}"
CONTEXT_BUDGET_TOKENS="${CONTEXT_BUDGET_TOKENS:-900}"
RETRIEVAL_DIR="${RETRIEVAL_DIR:-}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

ARGS=(
  --dataset "$DATASET"
  --generator "$GENERATOR"
  --methods $METHODS
  --dense_model "$DENSE_MODEL"
  --dense_pooling "$DENSE_POOLING"
  --sparse_model "$SPARSE_MODEL"
  --granularity "$GRANULARITY"
  --umg_granularities $UMG_GRANULARITIES
  --topk "$TOPK"
  --context_budget_tokens "$CONTEXT_BUDGET_TOKENS"
  --output_dir "$OUTPUT_DIR"
  --device cuda
)

if [ -n "$MAX_QUESTIONS" ]; then
  ARGS+=(--max_questions "$MAX_QUESTIONS")
fi

if [ "${BUILD_SPARSE:-0}" = "1" ]; then
  ARGS+=(--build_sparse)
fi

if [ "${BUILD_DENSE:-0}" = "1" ]; then
  ARGS+=(--build_dense)
fi

if [ -n "$RETRIEVAL_DIR" ]; then
  ARGS+=(--retrieval_dir "$RETRIEVAL_DIR")
fi

if [ "$SKIP_EXISTING" = "1" ]; then
  ARGS+=(--skip_existing)
fi

CUDA_VISIBLE_DEVICES="$GPU_ID" python run_generation_eval.py "${ARGS[@]}"
