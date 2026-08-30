#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from umgprag.data import load_validation_data, records_with_gold_answer
from umgprag.metrics import answer_hit
from umgprag.strategies import StrategyFactory, build_strategy


RETRIEVAL_METHODS = [
    "standard_rag",
    "summarized_rag",
    "splade_only",
    "simple_hybrid",
    "reranker",
    "longrag",
    "umg",
    "umgp",
]

DEFAULT_RETRIEVAL_METHODS = ["standard_rag", "splade_only", "simple_hybrid", "umg", "umgp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval strategies for fine-grained RAG.")
    parser.add_argument("--datasets", nargs="+", default=["nq", "hotpotqa"], choices=["nq", "hotpotqa"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=DEFAULT_RETRIEVAL_METHODS,
        choices=RETRIEVAL_METHODS,
    )
    parser.add_argument("--dense_model", default="bge-m3")
    parser.add_argument("--dense_pooling", default="auto", choices=["auto", "mean", "cls", "eos"])
    parser.add_argument("--sparse_model", default="naver/splade-cocondenser-ensembledistil")
    parser.add_argument("--reranker_model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--granularity", type=int, default=4, help="Single granularity for SPLADE/hybrid/reranker baselines.")
    parser.add_argument(
        "--umg_granularities",
        nargs="+",
        type=int,
        default=[2, 4, 8, 16, 32],
        help="Granularities used by umg/umgp.",
    )
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max_questions", type=int, default=None)
    parser.add_argument("--context_budget_tokens", type=int, default=900)
    parser.add_argument("--cache_dir", default="database_cache")
    parser.add_argument("--data_root", default="kilt_data_processing")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--build_dense", action="store_true", help="Build missing dense caches for the requested pooling.")
    parser.add_argument("--build_sparse", action="store_true", help="Build missing SPLADE CSR caches.")
    parser.add_argument("--dense_batch_size", type=int, default=16)
    parser.add_argument("--splade_batch_size", type=int, default=4)
    parser.add_argument("--skip_existing", action="store_true", help="Skip complete existing result files.")
    parser.add_argument("--output_dir", default="results/retrieval")
    return parser.parse_args()


def write_json_atomic(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def is_complete_retrieval_result(path: Path, args: argparse.Namespace, dataset: str, method: str, records: list[dict]) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if data.get("complete") is not True or data.get("retrieval_text_full") is not True:
        return False
    expected = {
        "dataset": dataset,
        "method": method,
        "dense_model": args.dense_model,
        "dense_pooling": args.dense_pooling,
        "sparse_model": args.sparse_model,
        "topk": args.topk,
        "num_questions": len(records),
    }
    for key, value in expected.items():
        if data.get(key) != value:
            return False
    examples = data.get("examples")
    if not isinstance(examples, list) or len(examples) != len(records):
        return False
    expected_ids = {str(rec.get("id", "")) for rec in records}
    seen_ids = {str(example.get("id", "")) for example in examples}
    if expected_ids != seen_ids:
        return False
    for example in examples:
        retrieved = example.get("retrieved")
        if not isinstance(retrieved, list):
            return False
        for row in retrieved:
            if not isinstance(row, dict) or "text" not in row:
                return False
    return True


def evaluate_one(args: argparse.Namespace, dataset: str, method: str) -> dict:
    records = records_with_gold_answer(load_validation_data(dataset, args.data_root))
    if args.max_questions is not None:
        records = records[: args.max_questions]

    factory = StrategyFactory(
        dataset=dataset,
        dense_model=args.dense_model,
        sparse_model=args.sparse_model,
        cache_dir=args.cache_dir,
        device=args.device,
        dense_pooling=args.dense_pooling,
        build_dense=args.build_dense,
        build_sparse=args.build_sparse,
        dense_batch_size=args.dense_batch_size,
        splade_batch_size=args.splade_batch_size,
    )
    strategy = build_strategy(
        method,
        factory,
        granularity=args.granularity,
        umg_granularities=args.umg_granularities,
        reranker_model=args.reranker_model,
        context_budget_tokens=args.context_budget_tokens,
    )

    hits = []
    examples = []
    for rec in tqdm(records, desc=f"{dataset}/{method}", unit="q"):
        answer = (rec.get("output") or [{}])[0].get("answer", "")
        results = strategy.retrieve(rec["input"].strip(), topk=args.topk)
        hit = int(answer_hit(answer, results))
        hits.append(hit)
        examples.append(
            {
                "id": rec.get("id", ""),
                "question": rec.get("input", ""),
                "answer": answer,
                "hit": hit,
                "retrieved": [
                    {
                        "rank": row.get("rank"),
                        "score": row.get("score"),
                        "doc_id": row.get("doc_id"),
                        "chunk_id": row.get("chunk_id"),
                        "granularity": row.get("granularity"),
                        "source_chunk_id": row.get("source_chunk_id"),
                        "source_granularity": row.get("source_granularity"),
                        "promoted_from_granularity": row.get("promoted_from_granularity"),
                        "promoted_to_granularity": row.get("promoted_to_granularity"),
                        "evidence_count": row.get("evidence_count"),
                        "supplemental_count": row.get("supplemental_count"),
                        "supplemental_evidence": row.get("supplemental_evidence"),
                        "text": row.get("text", ""),
                    }
                    for row in results
                ],
            }
        )
    score = float(np.mean(hits)) if hits else 0.0
    return {
        "dataset": dataset,
        "method": method,
        "dense_model": args.dense_model,
        "dense_pooling": args.dense_pooling,
        "sparse_model": args.sparse_model,
        "granularity": args.granularity,
        "umg_granularities": args.umg_granularities,
        "topk": args.topk,
        "num_questions": len(records),
        "answer_recall_at_k": score,
        "complete": True,
        "retrieval_text_full": True,
        "examples": examples,
    }


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "method",
        "dense_model",
        "dense_pooling",
        "sparse_model",
        "granularity",
        "topk",
        "num_questions",
        "answer_recall_at_k",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in args.datasets:
        for method in args.methods:
            records = records_with_gold_answer(load_validation_data(dataset, args.data_root))
            if args.max_questions is not None:
                records = records[: args.max_questions]
            path = out_dir / f"{dataset}_{method}_retrieval.json"
            if args.skip_existing and is_complete_retrieval_result(path, args, dataset, method, records):
                print(f"[skip] {dataset}/{method}: complete result exists at {path}")
                result = json.loads(path.read_text(encoding="utf-8"))
                rows.append(result)
                continue
            try:
                result = evaluate_one(args, dataset, method)
            except Exception as exc:
                print(f"[error] {dataset}/{method}: {exc}")
                result = {
                    "dataset": dataset,
                    "method": method,
                    "dense_model": args.dense_model,
                    "dense_pooling": args.dense_pooling,
                    "sparse_model": args.sparse_model,
                    "granularity": args.granularity,
                    "topk": args.topk,
                    "num_questions": 0,
                    "answer_recall_at_k": 0.0,
                    "error": str(exc),
                    "complete": False,
                }
            rows.append(result)
            write_json_atomic(path, result)
            print(f"[done] {dataset}/{method}: AR@{args.topk}={result.get('answer_recall_at_k', 0.0):.4f}")
    write_summary_csv(out_dir / "summary.csv", rows)
    write_json_atomic(out_dir / "summary.json", rows)
    print(f"[done] Wrote {out_dir}")


if __name__ == "__main__":
    main()
