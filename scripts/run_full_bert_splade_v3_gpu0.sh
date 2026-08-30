#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export GPU_ID="${GPU_ID:-0}"
export SPARSE_MODEL="${SPARSE_MODEL:-naver/splade-v3}"
export OUTPUT_BASE="${OUTPUT_BASE:-results/full_splade_v3/bert}"
export BUILD_SPARSE="${BUILD_SPARSE:-1}"

exec ./scripts/run_full_bert_gpu0.sh
