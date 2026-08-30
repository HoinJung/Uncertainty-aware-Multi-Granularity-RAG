#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-UMGP_RAG_COMPARISONS}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"

conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
conda run -n "$ENV_NAME" python -m pip install --upgrade pip
conda run -n "$ENV_NAME" python -m pip install -r requirements.txt
conda run -n "$ENV_NAME" python -m pip install "transformers==4.40.0"
conda run -n "$ENV_NAME" python -m pip install llmlingua
conda run -n "$ENV_NAME" python -m pip install lightrag-hku
conda run -n "$ENV_NAME" python -m pip install sentencepiece protobuf

mkdir -p external
if [ ! -d external/PINE ]; then
  git clone https://github.com/wzq016/PINE.git external/PINE
fi
conda run -n "$ENV_NAME" python -m pip install -e external/PINE
if [ ! -d external/Ms-PoE ]; then
  git clone https://github.com/VITA-Group/Ms-PoE.git external/Ms-PoE
fi
if [ ! -d external/REPLUG ]; then
  git clone https://github.com/SashaBoguraev/REPLUG.git external/REPLUG
fi

echo "[done] Created $ENV_NAME. Activate with: conda activate $ENV_NAME"
