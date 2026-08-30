#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export GPU_ID="${GPU_ID:-2}"
export SPARSE_MODEL="${SPARSE_MODEL:-naver/splade-v3}"
export OUTPUT_BASE="${OUTPUT_BASE:-results/full_splade_v3/qwen}"
export BUILD_SPARSE="${BUILD_SPARSE:-0}"

exec ./scripts/run_full_qwen3_gpu2.sh
