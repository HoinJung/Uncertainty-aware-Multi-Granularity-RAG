#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU_ID="${GPU_ID:-0}"
DENSE_MODEL="${DENSE_MODEL:-bert}"
DENSE_POOLING="${DENSE_POOLING:-auto}"
SPARSE_MODEL="${SPARSE_MODEL:-naver/splade-cocondenser-ensembledistil}"
DATASETS="${DATASETS:-nq hotpotqa}"
GENERATORS="${GENERATORS:-qwen llama}"
RETRIEVAL_METHODS="${RETRIEVAL_METHODS:-standard_rag longrag}"
GENERATION_METHODS="${GENERATION_METHODS:-${COMPARISON_METHODS:-standard_rag summarized_rag longrag longllmlingua ms_poe_fixed pine lightrag}}"
GENERATION_PREFILL_METHODS="${GENERATION_PREFILL_METHODS:-standard_rag}"
TOPK="${TOPK:-5}"
MAX_QUESTIONS="${MAX_QUESTIONS:-}"
CONTEXT_BUDGET_TOKENS="${CONTEXT_BUDGET_TOKENS:-900}"
CACHE_DIR="${CACHE_DIR:-database_cache}"
OUTPUT_BASE="${OUTPUT_BASE:-results/comparisons/bert}"
RETRIEVAL_DIR="${RETRIEVAL_DIR:-}"
RETRIEVAL_SOURCE_DIR="${RETRIEVAL_SOURCE_DIR:-}"
RUN_RETRIEVAL="${RUN_RETRIEVAL:-1}"
CONTEXT_CACHE_DIR="${CONTEXT_CACHE_DIR:-results/compressed_contexts}"
GENERATION_SOURCE_DIRS="${GENERATION_SOURCE_DIRS:-}"
LLMLINGUA_GPU_ID="${LLMLINGUA_GPU_ID:-}"
LLMLINGUA_DEVICE="${LLMLINGUA_DEVICE:-}"
LLMLINGUA_TORCH_DTYPE="${LLMLINGUA_TORCH_DTYPE:-bfloat16}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PINE_REPO="${PINE_REPO:-external/PINE}"
MS_POE_REPO="${MS_POE_REPO:-external/Ms-PoE}"
MS_POE_IMPL="${MS_POE_IMPL:-bair_position_hook}"
MS_POE_APPLY_LAYERS="${MS_POE_APPLY_LAYERS:-}"
MS_POE_HEAD_TYPE="${MS_POE_HEAD_TYPE:-normal}"
MS_POE_COMPRESS_RATIO_MIN="${MS_POE_COMPRESS_RATIO_MIN:-1.2}"
MS_POE_COMPRESS_RATIO_MAX="${MS_POE_COMPRESS_RATIO_MAX:-1.8}"
MS_POE_MIN_PROMPT_TOKENS="${MS_POE_MIN_PROMPT_TOKENS:-8192}"
BUILD_LIGHTRAG="${BUILD_LIGHTRAG:-1}"
LIGHTRAG_WORKING_DIR="${LIGHTRAG_WORKING_DIR:-$OUTPUT_BASE/lightrag_db}"
LIGHTRAG_MODE="${LIGHTRAG_MODE:-hybrid}"
LIGHTRAG_LLM_MODEL="${LIGHTRAG_LLM_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
LIGHTRAG_MAX_DOCS="${LIGHTRAG_MAX_DOCS:-}"
DENSE_BATCH_SIZE="${DENSE_BATCH_SIZE:-16}"
SPLADE_BATCH_SIZE="${SPLADE_BATCH_SIZE:-4}"
BUILD_DENSE="${BUILD_DENSE:-1}"
BUILD_SUMMARIES="${BUILD_SUMMARIES:-1}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}"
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

contains_word() {
  case " $1 " in
    *" $2 "*) return 0 ;;
    *) return 1 ;;
  esac
}

common_args=(
  --dense_model "$DENSE_MODEL"
  --dense_pooling "$DENSE_POOLING"
  --sparse_model "$SPARSE_MODEL"
  --topk "$TOPK"
  --context_budget_tokens "$CONTEXT_BUDGET_TOKENS"
  --cache_dir "$CACHE_DIR"
  --device cuda
  --dense_batch_size "$DENSE_BATCH_SIZE"
  --splade_batch_size "$SPLADE_BATCH_SIZE"
)

if [ -n "$MAX_QUESTIONS" ]; then
  common_args+=(--max_questions "$MAX_QUESTIONS")
fi
if [ "$BUILD_DENSE" = "1" ]; then
  common_args+=(--build_dense)
fi
if [ "$SKIP_EXISTING" = "1" ]; then
  common_args+=(--skip_existing)
fi

if [ "$BUILD_SUMMARIES" = "1" ]; then
  run_cmd python build_summaries.py --datasets $DATASETS --dense_model "$DENSE_MODEL" --dense_pooling "$DENSE_POOLING" --cache_dir "$CACHE_DIR"
fi

if [ -z "$RETRIEVAL_DIR" ]; then
  RETRIEVAL_DIR="$OUTPUT_BASE/retrieval"
fi

if [ -n "$RETRIEVAL_SOURCE_DIR" ]; then
  mkdir -p "$RETRIEVAL_DIR"
  for dataset in $DATASETS; do
    for method in $RETRIEVAL_METHODS; do
      src="$RETRIEVAL_SOURCE_DIR/${dataset}_${method}_retrieval.json"
      dst="$RETRIEVAL_DIR/${dataset}_${method}_retrieval.json"
      if [ -f "$src" ] && [ ! -f "$dst" ]; then
        run_cmd cp "$src" "$dst"
      fi
    done
  done
fi

if [ "$RUN_RETRIEVAL" = "1" ]; then
  run_cmd env CUDA_VISIBLE_DEVICES="$GPU_ID" python run_retrieval_eval.py \
    --datasets $DATASETS \
    --methods $RETRIEVAL_METHODS \
    "${common_args[@]}" \
    --output_dir "$RETRIEVAL_DIR"
else
  echo "[reuse] Retrieval dir: $RETRIEVAL_DIR"
fi

if contains_word "$GENERATION_METHODS" "lightrag"; then
  lightrag_args=(
    --datasets $DATASETS
    --dense_model "$DENSE_MODEL"
    --dense_pooling "$DENSE_POOLING"
    --sparse_model "$SPARSE_MODEL"
    --topk "$TOPK"
    --context_budget_tokens "$CONTEXT_BUDGET_TOKENS"
    --cache_dir "$CACHE_DIR"
    --device cuda
    --dense_batch_size "$DENSE_BATCH_SIZE"
    --lightrag_working_dir "$LIGHTRAG_WORKING_DIR"
    --lightrag_mode "$LIGHTRAG_MODE"
    --lightrag_llm_model "$LIGHTRAG_LLM_MODEL"
    --output_dir "$RETRIEVAL_DIR"
  )
  if [ -n "$MAX_QUESTIONS" ]; then
    lightrag_args+=(--max_questions "$MAX_QUESTIONS")
  fi
  if [ -n "$LIGHTRAG_MAX_DOCS" ]; then
    lightrag_args+=(--lightrag_max_docs "$LIGHTRAG_MAX_DOCS")
  fi
  if [ "$BUILD_LIGHTRAG" = "1" ]; then
    lightrag_args+=(--build_index)
  fi
  if [ "$SKIP_EXISTING" = "1" ]; then
    lightrag_args+=(--skip_existing)
  fi
  run_cmd env CUDA_VISIBLE_DEVICES="$GPU_ID" python run_lightrag_retrieval.py "${lightrag_args[@]}"
fi

if [ -z "$GENERATION_SOURCE_DIRS" ]; then
  case "$DENSE_MODEL" in
    bert)
      GENERATION_SOURCE_DIRS="results/full/bert/generation"
      ;;
    bge-m3)
      GENERATION_SOURCE_DIRS="results/full/bge-m3/generation"
      ;;
    qwen)
      GENERATION_SOURCE_DIRS="results/full/qwen/generation results/full/qwen_nq/generation results/full/qwen_hotpotqa/generation"
      ;;
  esac
fi

prefill_args=()
if [ -n "$MAX_QUESTIONS" ]; then
  prefill_args+=(--max_questions "$MAX_QUESTIONS")
fi
if [ -n "$GENERATION_SOURCE_DIRS" ]; then
  run_cmd python prefill_generation_results.py \
    --source_dirs $GENERATION_SOURCE_DIRS \
    --output_dir "$OUTPUT_BASE/generation" \
    --datasets $DATASETS \
    --generators $GENERATORS \
    --methods $GENERATION_PREFILL_METHODS \
    --dense_model "$DENSE_MODEL" \
    --dense_pooling "$DENSE_POOLING" \
    --sparse_model "$SPARSE_MODEL" \
    --topk "$TOPK" \
    "${prefill_args[@]}"
fi

generation_extra=()
if [ "$CONTINUE_ON_ERROR" = "1" ]; then
  generation_extra+=(--continue_on_error)
fi

for dataset in $DATASETS; do
  for generator in $GENERATORS; do
    methods_for_generator=()
    for method in $GENERATION_METHODS; do
      methods_for_generator+=("$method")
    done
    if [ "${#methods_for_generator[@]}" -eq 0 ]; then
      continue
    fi
    generation_visible_gpus="$GPU_ID"
    generation_llmlingua_device="$LLMLINGUA_DEVICE"
    if contains_word "$GENERATION_METHODS" "longllmlingua" && [ -n "$LLMLINGUA_GPU_ID" ] && [ "$LLMLINGUA_GPU_ID" != "$GPU_ID" ]; then
      generation_visible_gpus="$GPU_ID,$LLMLINGUA_GPU_ID"
      if [ -z "$generation_llmlingua_device" ]; then
        generation_llmlingua_device="cuda:1"
      fi
    fi
    run_cmd env CUDA_VISIBLE_DEVICES="$generation_visible_gpus" PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" python run_generation_eval.py \
      --dataset "$dataset" \
      --generator "$generator" \
      --methods "${methods_for_generator[@]}" \
      "${common_args[@]}" \
      "${generation_extra[@]}" \
      --retrieval_dir "$RETRIEVAL_DIR" \
      --context_cache_dir "$CONTEXT_CACHE_DIR" \
      --llmlingua_device "$generation_llmlingua_device" \
      --llmlingua_torch_dtype "$LLMLINGUA_TORCH_DTYPE" \
      --pine_repo "$PINE_REPO" \
      --ms_poe_repo "$MS_POE_REPO" \
      --ms_poe_impl "$MS_POE_IMPL" \
      --ms_poe_apply_layers "$MS_POE_APPLY_LAYERS" \
      --ms_poe_head_type "$MS_POE_HEAD_TYPE" \
      --ms_poe_compress_ratio_min "$MS_POE_COMPRESS_RATIO_MIN" \
      --ms_poe_compress_ratio_max "$MS_POE_COMPRESS_RATIO_MAX" \
      --ms_poe_min_prompt_tokens "$MS_POE_MIN_PROMPT_TOKENS" \
      --output_dir "$OUTPUT_BASE/generation"
  done
done

run_cmd python summarize_results.py --input_dir "$OUTPUT_BASE" --output "$OUTPUT_BASE/summary.csv"
run_cmd python make_report.py --method_preset comparison --input_dir "$OUTPUT_BASE" --output "$OUTPUT_BASE/report.html"
if [ "$RUN_GLOBAL_REPORT" = "1" ]; then
  run_cmd python make_report.py --input_dir results --output results/full_report.html
fi
