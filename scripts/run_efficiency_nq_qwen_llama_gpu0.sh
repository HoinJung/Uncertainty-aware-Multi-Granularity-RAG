#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MAIN_GPU="${MAIN_GPU:-0}"
AUX_GPU="${AUX_GPU:-1}"
DATASET="${DATASET:-nq}"
DENSE_MODEL="${DENSE_MODEL:-qwen}"
DENSE_POOLING="${DENSE_POOLING:-eos}"
GENERATOR="${GENERATOR:-llama}"
METHODS="${METHODS:-standard_rag summarized_rag longllmlingua longrag ms_poe_fixed pine replug simple_hybrid umg umgp}"
SAMPLE_SIZE="${SAMPLE_SIZE:-100}"
SPARSE_MODEL="${SPARSE_MODEL:-naver/splade-cocondenser-ensembledistil}"
RERANKER_MODEL="${RERANKER_MODEL:-BAAI/bge-reranker-v2-m3}"
GRANULARITY="${GRANULARITY:-4}"
UMG_GRANULARITIES="${UMG_GRANULARITIES:-2 4 8 16 32}"
TOPK="${TOPK:-5}"
CONTEXT_BUDGET_TOKENS="${CONTEXT_BUDGET_TOKENS:-900}"
CACHE_DIR="${CACHE_DIR:-database_cache}"
DENSE_BATCH_SIZE="${DENSE_BATCH_SIZE:-16}"
SPLADE_BATCH_SIZE="${SPLADE_BATCH_SIZE:-4}"
BUILD_DENSE="${BUILD_DENSE:-0}"
BUILD_SPARSE="${BUILD_SPARSE:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-results/efficiency/nq_qwen_llama}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DRY_RUN="${DRY_RUN:-0}"
POLL_SECONDS="${POLL_SECONDS:-0.5}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Optional. If set, the benchmark holds this model on AUX_GPU during summarized_rag
# so peak-memory accounting reflects an on-the-fly summarizer assumption.
SUMMARIZED_AUX_MODEL="${SUMMARIZED_AUX_MODEL:-}"

LLMLINGUA_MODEL="${LLMLINGUA_MODEL:-}"
LLMLINGUA_TORCH_DTYPE="${LLMLINGUA_TORCH_DTYPE:-bfloat16}"
LLMLINGUA_RATE="${LLMLINGUA_RATE:-0.55}"
LLMLINGUA_DYNAMIC_RATIO="${LLMLINGUA_DYNAMIC_RATIO:-0.3}"
LLMLINGUA_CONTEXT_BUDGET="${LLMLINGUA_CONTEXT_BUDGET:-+100}"

MS_POE_IMPL="${MS_POE_IMPL:-bair_position_hook}"
MS_POE_APPLY_LAYERS="${MS_POE_APPLY_LAYERS:-}"
MS_POE_HEAD_TYPE="${MS_POE_HEAD_TYPE:-normal}"
MS_POE_COMPRESS_RATIO_MIN="${MS_POE_COMPRESS_RATIO_MIN:-1.2}"
MS_POE_COMPRESS_RATIO_MAX="${MS_POE_COMPRESS_RATIO_MAX:-1.8}"
MS_POE_MIN_PROMPT_TOKENS="${MS_POE_MIN_PROMPT_TOKENS:-8192}"
PINE_REPO="${PINE_REPO:-external/PINE}"
MS_POE_REPO="${MS_POE_REPO:-external/Ms-PoE}"
REPLUG_TEMPERATURE="${REPLUG_TEMPERATURE:-0.1}"
REPLUG_MAX_NEW_TOKENS="${REPLUG_MAX_NEW_TOKENS:-50}"
REPLUG_MAX_INPUT_TOKENS="${REPLUG_MAX_INPUT_TOKENS:-0}"

args=(
  --dataset "$DATASET"
  --dense_model "$DENSE_MODEL"
  --dense_pooling "$DENSE_POOLING"
  --generator "$GENERATOR"
  --methods $METHODS
  --sample_size "$SAMPLE_SIZE"
  --main_gpu "$MAIN_GPU"
  --aux_gpu "$AUX_GPU"
  --poll_seconds "$POLL_SECONDS"
  --sparse_model "$SPARSE_MODEL"
  --reranker_model "$RERANKER_MODEL"
  --granularity "$GRANULARITY"
  --umg_granularities $UMG_GRANULARITIES
  --topk "$TOPK"
  --context_budget_tokens "$CONTEXT_BUDGET_TOKENS"
  --cache_dir "$CACHE_DIR"
  --dense_batch_size "$DENSE_BATCH_SIZE"
  --splade_batch_size "$SPLADE_BATCH_SIZE"
  --python_bin "$PYTHON_BIN"
  --output_dir "$OUTPUT_DIR"
  --pytorch_cuda_alloc_conf "$PYTORCH_CUDA_ALLOC_CONF"
  --llmlingua_torch_dtype "$LLMLINGUA_TORCH_DTYPE"
  --llmlingua_rate "$LLMLINGUA_RATE"
  --llmlingua_dynamic_ratio "$LLMLINGUA_DYNAMIC_RATIO"
  --llmlingua_context_budget "$LLMLINGUA_CONTEXT_BUDGET"
  --pine_repo "$PINE_REPO"
  --ms_poe_repo "$MS_POE_REPO"
  --ms_poe_impl "$MS_POE_IMPL"
  --ms_poe_apply_layers "$MS_POE_APPLY_LAYERS"
  --ms_poe_head_type "$MS_POE_HEAD_TYPE"
  --ms_poe_compress_ratio_min "$MS_POE_COMPRESS_RATIO_MIN"
  --ms_poe_compress_ratio_max "$MS_POE_COMPRESS_RATIO_MAX"
  --ms_poe_min_prompt_tokens "$MS_POE_MIN_PROMPT_TOKENS"
  --replug_temperature "$REPLUG_TEMPERATURE"
  --replug_max_new_tokens "$REPLUG_MAX_NEW_TOKENS"
  --replug_max_input_tokens "$REPLUG_MAX_INPUT_TOKENS"
)

if [ "$BUILD_DENSE" = "1" ]; then
  args+=(--build_dense)
fi

if [ "$BUILD_SPARSE" = "1" ]; then
  args+=(--build_sparse)
fi

if [ "$DRY_RUN" = "1" ]; then
  args+=(--dry_run)
fi

if [ -n "$SUMMARIZED_AUX_MODEL" ]; then
  args+=(--summarized_aux_model "$SUMMARIZED_AUX_MODEL")
fi

if [ -n "$LLMLINGUA_MODEL" ]; then
  args+=(--llmlingua_model "$LLMLINGUA_MODEL")
fi

printf '+'
printf ' %q' "$PYTHON_BIN" benchmark_efficiency.py "${args[@]}"
printf '\n'
"$PYTHON_BIN" benchmark_efficiency.py "${args[@]}"
