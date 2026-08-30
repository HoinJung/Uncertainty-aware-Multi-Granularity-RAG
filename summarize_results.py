#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize retrieval/generation JSON outputs.")
    parser.add_argument("--input_dir", default="results")
    parser.add_argument("--output", default="results/summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fields = [
        "dataset",
        "generator",
        "method",
        "dense_model",
        "dense_pooling",
        "sparse_model",
        "granularity",
        "num_questions",
        "answer_recall_at_k",
        "exact_match",
        "f1",
        "answer_recall_generation",
        "error",
        "file",
    ]
    rows = []
    seen = set()
    for path in sorted(Path(args.input_dir).rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, list):
            candidates = data
        else:
            candidates = [data]
        for obj in candidates:
            row = {
                "file": str(path),
                "dataset": obj.get("dataset", ""),
                "generator": obj.get("generator", ""),
                "method": obj.get("method", ""),
                "dense_model": obj.get("dense_model", ""),
                "dense_pooling": obj.get("dense_pooling", ""),
                "sparse_model": obj.get("sparse_model", ""),
                "granularity": obj.get("granularity", ""),
                "num_questions": obj.get("num_questions", ""),
                "answer_recall_at_k": obj.get("answer_recall_at_k", ""),
                "exact_match": "",
                "f1": "",
                "answer_recall_generation": "",
                "error": obj.get("error", ""),
            }
            gen = obj.get("generation_metrics") or {}
            row.update(
                {
                    "exact_match": gen.get("exact_match", ""),
                    "f1": gen.get("f1", ""),
                    "answer_recall_generation": gen.get("answer_recall_generation", ""),
                }
            )
            signature = tuple(row.get(field, "") for field in fields[:-1])
            if signature in seen:
                continue
            seen.add(signature)
            rows.append(row)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[done] Wrote {out}")


if __name__ == "__main__":
    main()
