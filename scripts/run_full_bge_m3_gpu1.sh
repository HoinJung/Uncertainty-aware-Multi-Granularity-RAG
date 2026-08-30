#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU_ID="${GPU_ID:-1}"
DENSE_MODEL="${DENSE_MODEL:-bge-m3}"
DENSE_POOLING="${DENSE_POOLING:-cls}"
SPARSE_MODEL="${SPARSE_MODEL:-naver/splade-cocondenser-ensembledistil}"
RERANKER_MODEL="${RERANKER_MODEL:-BAAI/bge-reranker-v2-m3}"
DATASETS="${DATASETS:-nq hotpotqa}"
GENERATORS="${GENERATORS:-qwen llama}"
METHODS="${METHODS:-standard_rag simple_hybrid umg umgp}"
GRANULARITIES="${GRANULARITIES:-standard 2 4 8 16 32}"
GRANULARITY="${GRANULARITY:-4}"
UMG_GRANULARITIES="${UMG_GRANULARITIES:-2 4 8 16 32}"
TOPK="${TOPK:-5}"
MAX_QUESTIONS="${MAX_QUESTIONS:-}"
CONTEXT_BUDGET_TOKENS="${CONTEXT_BUDGET_TOKENS:-900}"
CACHE_DIR="${CACHE_DIR:-database_cache}"
OUTPUT_BASE="${OUTPUT_BASE:-results/full/bge-m3}"
BUILD_DENSE="${BUILD_DENSE:-1}"
BUILD_SPARSE="${BUILD_SPARSE:-0}"
DENSE_BATCH_SIZE="${DENSE_BATCH_SIZE:-16}"
SPLADE_BATCH_SIZE="${SPLADE_BATCH_SIZE:-4}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
RUN_GLOBAL_REPORT="${RUN_GLOBAL_REPORT:-1}"
SPARSE_WAIT_SECONDS="${SPARSE_WAIT_SECONDS:-500000}"
SPARSE_WAIT_INTERVAL="${SPARSE_WAIT_INTERVAL:-300}"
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

mode_from_granularity() {
  case "$1" in
    standard|doc|document) printf 'standard_rag' ;;
    *) printf 'chunk_%s' "$1" ;;
  esac
}

missing_sparse_caches() {
  local sparse_slug mode emb items
  sparse_slug="$(printf '%s' "$SPARSE_MODEL" | sed 's/[^A-Za-z0-9._-]/_/g; s/^_*//; s/_*$//')"
  for dataset in $DATASETS; do
    for granularity in $GRANULARITIES; do
      mode="$(mode_from_granularity "$granularity")"
      emb="$CACHE_DIR/${dataset}_splade-${sparse_slug}_${mode}_embeddings_csr.npz"
      items="$CACHE_DIR/${dataset}_splade-${sparse_slug}_${mode}_items.jsonl"
      if [ ! -f "$emb" ] || [ ! -f "$items" ]; then
        printf '%s\n' "$emb"
      fi
    done
  done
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

wait_for_sparse_caches() {
  if ! methods_need_sparse; then
    return 0
  fi
  if [ "$BUILD_SPARSE" = "1" ]; then
    build_sparse_caches
    return 0
  fi
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] would wait for shared SPLADE caches from the BERT/GPU0 run"
    return 0
  fi

  local deadline missing
  deadline=$((SECONDS + SPARSE_WAIT_SECONDS))
  while true; do
    mapfile -t missing < <(missing_sparse_caches)
    if [ "${#missing[@]}" -eq 0 ]; then
      echo "[ready] Found shared sparse caches for $SPARSE_MODEL"
      return 0
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "[error] Timed out waiting for sparse caches. First missing cache: ${missing[0]}" >&2
      echo "[hint] Start scripts/run_full_bert_gpu0.sh first, or rerun this script with BUILD_SPARSE=1." >&2
      return 1
    fi
    echo "[wait] Waiting for ${#missing[@]} sparse caches. First missing: ${missing[0]}"
    sleep "$SPARSE_WAIT_INTERVAL"
  done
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

wait_for_sparse_caches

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
