#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export GPU_ID="${GPU_ID:-1}"
export DENSE_MODEL="${DENSE_MODEL:-bge-m3}"
export DENSE_POOLING="${DENSE_POOLING:-cls}"
export OUTPUT_BASE="${OUTPUT_BASE:-results/comparisons/bge-m3}"

exec ./scripts/run_comparison_bert_gpu0.sh
