#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU_ID="${GPU_ID:-0}"
DENSE_MODEL="${DENSE_MODEL:-bge-m3}"
DENSE_POOLING="${DENSE_POOLING:-auto}"
SPARSE_MODEL="${SPARSE_MODEL:-naver/splade-cocondenser-ensembledistil}"
DATASETS="${DATASETS:-nq hotpotqa}"
GRANULARITIES="${GRANULARITIES:-standard 2 4 8 16 32}"
BATCH_SIZE="${BATCH_SIZE:-4}"
DENSE_BATCH_SIZE="${DENSE_BATCH_SIZE:-16}"

ARGS=(
  --datasets $DATASETS
  --dense_model "$DENSE_MODEL"
  --dense_pooling "$DENSE_POOLING"
  --sparse_model "$SPARSE_MODEL"
  --granularities $GRANULARITIES
  --dense_batch_size "$DENSE_BATCH_SIZE"
  --batch_size "$BATCH_SIZE"
  --device cuda
)

if [ "${BUILD_DENSE:-0}" = "1" ]; then
  ARGS+=(--build_dense)
fi

CUDA_VISIBLE_DEVICES="$GPU_ID" python build_splade_caches.py "${ARGS[@]}"
