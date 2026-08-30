#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export GPU_ID="${GPU_ID:-2}"
export DENSE_MODEL="${DENSE_MODEL:-qwen}"
export DENSE_POOLING="${DENSE_POOLING:-eos}"
export OUTPUT_BASE="${OUTPUT_BASE:-results/comparisons/qwen}"

exec ./scripts/run_comparison_bert_gpu0.sh
