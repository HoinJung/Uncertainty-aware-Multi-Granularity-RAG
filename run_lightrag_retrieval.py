#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from umgprag.data import load_validation_data, records_with_gold_answer
from umgprag.lightrag_adapter import LightRAGConfig, LightRAGRunner
from umgprag.metrics import answer_hit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build/query LightRAG and export UMGP-RAG retrieval JSON files.")
    parser.add_argument("--datasets", nargs="+", default=["nq", "hotpotqa"], choices=["nq", "hotpotqa"])
    parser.add_argument("--dense_model", default="bge-m3")
    parser.add_argument("--dense_pooling", default="auto", choices=["auto", "mean", "cls", "eos"])
    parser.add_argument("--sparse_model", default="naver/splade-cocondenser-ensembledistil")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max_questions", type=int, default=None)
    parser.add_argument("--context_budget_tokens", type=int, default=900)
    parser.add_argument("--cache_dir", default="database_cache")
    parser.add_argument("--data_root", default="kilt_data_processing")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dense_batch_size", type=int, default=16)
    parser.add_argument("--lightrag_working_dir", default="results/lightrag_db")
    parser.add_argument("--lightrag_mode", default="hybrid", choices=["local", "global", "hybrid", "naive", "mix", "bypass"])
    parser.add_argument("--lightrag_llm_model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--lightrag_max_docs", type=int, default=None)
    parser.add_argument("--build_index", action="store_true")
    parser.add_argument("--overwrite_index_marker", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--output_dir", default="results/retrieval")
    return parser.parse_args()


def write_json_atomic(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def is_complete(path: Path, args: argparse.Namespace, dataset: str, records: list[dict]) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    expected = {
        "complete": True,
        "retrieval_text_full": True,
        "dataset": dataset,
        "method": "lightrag",
        "dense_model": args.dense_model,
        "dense_pooling": args.dense_pooling,
        "sparse_model": args.sparse_model,
        "topk": args.topk,
        "num_questions": len(records),
        "lightrag_mode": args.lightrag_mode,
    }
    for key, value in expected.items():
        if data.get(key) != value:
            return False
    examples = data.get("examples")
    return isinstance(examples, list) and len(examples) == len(records)


async def evaluate_dataset(args: argparse.Namespace, dataset: str) -> dict:
    records = records_with_gold_answer(load_validation_data(dataset, args.data_root))
    if args.max_questions is not None:
        records = records[: args.max_questions]

    cfg = LightRAGConfig(
        dataset=dataset,
        dense_model=args.dense_model,
        dense_pooling=args.dense_pooling,
        cache_dir=args.cache_dir,
        working_root=args.lightrag_working_dir,
        device=args.device,
        dense_batch_size=args.dense_batch_size,
        llm_model=args.lightrag_llm_model,
        mode=args.lightrag_mode,
        topk=args.topk,
        context_budget_tokens=args.context_budget_tokens,
        max_docs=args.lightrag_max_docs,
    )
    runner = LightRAGRunner(cfg)
    try:
        if args.build_index:
            marker = await runner.build_index(overwrite_marker=args.overwrite_index_marker)
        else:
            marker = {}

        hits = []
        examples = []
        for rec in tqdm(records, desc=f"{dataset}/lightrag", unit="q"):
            qid = str(rec.get("id", ""))
            answer = (rec.get("output") or [{}])[0].get("answer", "")
            context = await runner.query_context(rec["input"].strip())
            retrieved = [
                {
                    "rank": 1,
                    "score": None,
                    "doc_id": "lightrag",
                    "chunk_id": f"lightrag::{qid}",
                    "granularity": "lightrag",
                    "text": context,
                }
            ]
            hit = int(answer_hit(answer, retrieved))
            hits.append(hit)
            examples.append(
                {
                    "id": qid,
                    "question": rec.get("input", ""),
                    "answer": answer,
                    "hit": hit,
                    "retrieved": retrieved,
                }
            )
        return {
            "dataset": dataset,
            "method": "lightrag",
            "dense_model": args.dense_model,
            "dense_pooling": args.dense_pooling,
            "sparse_model": args.sparse_model,
            "granularity": "lightrag",
            "topk": args.topk,
            "num_questions": len(records),
            "answer_recall_at_k": float(np.mean(hits)) if hits else 0.0,
            "complete": True,
            "retrieval_text_full": True,
            "lightrag_mode": args.lightrag_mode,
            "lightrag_llm_model": args.lightrag_llm_model,
            "lightrag_working_dir": str(cfg.workspace),
            "lightrag_index": marker,
            "examples": examples,
        }
    finally:
        await runner.finalize()


async def main_async() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in args.datasets:
        records = records_with_gold_answer(load_validation_data(dataset, args.data_root))
        if args.max_questions is not None:
            records = records[: args.max_questions]
        path = out_dir / f"{dataset}_lightrag_retrieval.json"
        if args.skip_existing and is_complete(path, args, dataset, records):
            print(f"[skip] {dataset}/lightrag: complete result exists at {path}")
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        result = await evaluate_dataset(args, dataset)
        rows.append(result)
        write_json_atomic(path, result)
        print(f"[done] {dataset}/lightrag: AR@{args.topk}={result['answer_recall_at_k']:.4f}")
    write_json_atomic(out_dir / "lightrag_summary.json", rows)


def main() -> None:
    import asyncio

    asyncio.run(main_async())


if __name__ == "__main__":
    main()
