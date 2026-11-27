# Uncertainty-aware Multi-Granularity RAG

Clean reference implementation for **Uncertainty-aware Multi-Granularity RAG
(UMG-RAG)** and its parent-promotion extension **UMGP-RAG**.

The repository evaluates retrieval and generation for fine-grained RAG with interchangeable dense and sparse retrievers. The main methods are:

- `umg`: uncertainty-aware multi-granularity dense+sparse context selection.
- `umgp`: `umg` with parent promotion and overlap-aware de-duplication.

The code intentionally treats the sparse retriever as a plug-in expert. The default sparse model is SPLADE, but the method can use any sparse index that exposes scores over the same retrieval units.

The repository name is `Uncertainty-aware-Multi-Granularity-RAG`; the Python
package remains `umgprag` for compatibility with the experiment entry points.

## Methods

- `standard_rag`: dense document retrieval.
- `summarized_rag`: dense document retrieval with summarized reader context.
- `splade_only`: SPLADE retrieval at a fixed chunk size.
- `simple_hybrid`: fixed-granularity dense+SPLADE reciprocal-rank fusion.
- `reranker`: dense candidates reranked by a cross encoder.
- `longrag`: dense retrieval over longer chunks.
- `longllmlingua`: standard retrieval with LongLLMLingua prompt compression.
- `ms_poe_fixed`: standard retrieval with an MS-PoE-style position intervention.
- `pine`: standard retrieval with a PINE-style position intervention.
- `replug`: standard retrieval with REPLUG-style document-conditioned generation.
- `lightrag`: LightRAG retrieval exported into the same generation/evaluation interface.
- `umg`: proposed uncertainty-aware multi-granularity hybrid retrieval.
- `umgp`: proposed parent-promoted overlap-aware variant.

## Public Datasets And Models

Datasets:

- Natural Questions (NQ)
- HotPotQA

Dense retrievers:

- `bert` -> `bert-base-uncased`
- `bge-m3` -> `BAAI/bge-m3`
- `qwen` -> `Qwen/Qwen3-Embedding-4B`

Sparse retrievers:

- default: `naver/splade-cocondenser-ensembledistil`
- optional ablation: `naver/splade-v3`

Generators:

- `qwen` -> `Qwen/Qwen2.5-3B-Instruct`
- `llama` -> `meta-llama/Llama-3.2-3B-Instruct`

Optional comparison repositories:

- LongLLMLingua: `microsoft/LLMLingua`
- Ms-PoE: `VITA-Group/Ms-PoE`
- PINE: `wzq016/PINE`
- LightRAG: `HKUDS/LightRAG`
- REPLUG: `SashaBoguraev/REPLUG`

Some models require accepting their upstream licenses before downloading.

## Data Layout

### Reproduce the NQ and HotpotQA corpora

Download the [KILT Wikipedia snapshot and validation splits](https://github.com/facebookresearch/KILT)
and run the corpus builder from the repository root. The Wikipedia download is about 35 GiB.
If you already have the source files, pass their locations to the builder directly.

```bash
mkdir -p data/kilt
curl --fail --location https://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json \
  --output data/kilt/kilt_knowledgesource.json
curl --fail --location https://dl.fbaipublicfiles.com/KILT/nq-dev-kilt.jsonl \
  --output data/kilt/nq-dev-kilt.jsonl
curl --fail --location https://dl.fbaipublicfiles.com/KILT/hotpotqa-dev-kilt.jsonl \
  --output data/kilt/hotpotqa-dev-kilt.jsonl

python prepare_kilt_corpora.py \
  --wikipedia data/kilt/kilt_knowledgesource.json \
  --validation-dir data/kilt
```

The builder uses the [ordered Wikipedia page IDs](corpus_manifests/) from the
original experiments, including the 10,000 sampled distractors for each dataset.
It checks the validation provenance against those IDs and preserves the original
document order. The output contains 14,274 NQ documents and 20,519 HotpotQA
documents. The builder needs only Python's standard library and scans the
Wikipedia source once for both datasets. To build only one, pass
`--datasets nq` or `--datasets hotpotqa`.

```text
kilt_data_processing/
  nq/
    corpus.jsonl
    validation.jsonl
  hotpotqa/
    corpus.jsonl
    validation.jsonl
```

Install the requirements below, then build the retrieval-unit item caches.

```bash
for dataset in nq hotpotqa; do
  python build_item_caches.py \
    --dataset "$dataset" \
    --corpus_jsonl "kilt_data_processing/$dataset/corpus.jsonl" \
    --dense_models bert bge-m3 qwen \
    --granularities standard 2 4 8 16 32
done
```

The corpus uses one JSON object per line with `doc_id`, `title`, and `text`.
The item caches are written to `database_cache/`. Git ignores the downloaded
data, generated datasets, and caches.

The validation files can also be exported from the
[Hugging Face KILT tasks dataset](https://huggingface.co/datasets/facebook/kilt_tasks).
The original experiments used the revision pinned in this command.

```bash
python -m pip install datasets
mkdir -p data/kilt
python - <<'PY'
import json

from datasets import load_dataset

for dataset in ("nq", "hotpotqa"):
    rows = load_dataset(
        "facebook/kilt_tasks", dataset, split="validation",
        revision="0f7881c6bf693742af91a31b4d8f827db2f41233",
    )
    with open(f"data/kilt/{dataset}-dev-kilt.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
PY
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For optional comparison baselines:

```bash
./scripts/create_comparison_env.sh
```

## Build Caches

Build SPLADE caches for both datasets and all granularities:

```bash
GPU_ID=0 ./scripts/build_splade_bge.sh
```

Use SPLADE-v3 instead:

```bash
SPARSE_MODEL=naver/splade-v3 GPU_ID=0 ./scripts/build_splade_bge.sh
```

Dense caches are built on demand when scripts are run with `BUILD_DENSE=1`.

## Run Full Experiments

Run one dense retriever per GPU:

```bash
GPU_ID=0 ./scripts/run_full_bert_gpu0.sh
GPU_ID=1 ./scripts/run_full_bge_m3_gpu1.sh
GPU_ID=2 ./scripts/run_full_qwen3_gpu2.sh
```

Useful controls:

```bash
MAX_QUESTIONS=100 DRY_RUN=1 ./scripts/run_full_bge_m3_gpu1.sh
BUILD_SPARSE=1 ./scripts/run_full_qwen3_gpu2.sh
```

The default method set is:

```text
standard_rag splade_only simple_hybrid umg umgp
```

The BERT script owns shared SPLADE-only runs. BGE-M3 uses CLS pooling, and Qwen3-Embedding uses EOS pooling.

## Run Retrieval Or Generation Directly

Retrieval:

```bash
python run_retrieval_eval.py \
  --datasets nq hotpotqa \
  --methods standard_rag simple_hybrid umg umgp \
  --dense_model bge-m3 \
  --dense_pooling cls \
  --build_dense \
  --skip_existing
```

Generation from saved retrieval JSONs:

```bash
python run_generation_eval.py \
  --dataset nq \
  --generator llama \
  --methods standard_rag simple_hybrid umg umgp \
  --dense_model bge-m3 \
  --dense_pooling cls \
  --retrieval_dir results/full/bge-m3/retrieval \
  --skip_existing
```

## Reports

Create point-estimate and bootstrap reports from finished JSON files:

```bash
python summarize_results.py --input_dir results --output results/summary.csv
python make_report.py --input_dir results --output results/full_report.html
python make_bootstrap_report.py --input_dir results --output results/bootstrap_report.html
```

The bootstrap report uses saved per-question outputs; it does not rerun retrieval or generation.
