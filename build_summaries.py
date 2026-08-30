#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from umgprag.data import split_sentences, truncate_text
from umgprag.indexes import load_canonical_items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build document-level summaries used by summarized_rag.")
    parser.add_argument("--datasets", nargs="+", default=["nq", "hotpotqa"], choices=["nq", "hotpotqa"])
    parser.add_argument("--dense_model", default="bert", help="Only used to find the canonical standard item list.")
    parser.add_argument("--dense_pooling", default="auto", choices=["auto", "mean", "cls", "eos"])
    parser.add_argument("--cache_dir", default="database_cache")
    parser.add_argument("--summary_chars", type=int, default=900)
    parser.add_argument("--summary_sentences", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def summarize_item(item: dict, max_chars: int, max_sentences: int) -> str:
    title = (item.get("title") or "").strip()
    text = (item.get("full_text") or item.get("text") or "").strip()
    sentences = split_sentences(text)
    summary = " ".join(sentences[: max(1, max_sentences)]).strip()
    if title and title not in summary[: max(20, len(title) + 4)]:
        summary = f"{title}\n{summary}"
    return truncate_text(summary, max_chars)


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        out_path = cache_dir / f"{dataset}_falcon_summaries.json"
        if out_path.exists() and not args.overwrite:
            print(f"[skip] {out_path} exists; use --overwrite to rebuild")
            continue
        source_key, items = load_canonical_items(
            cache_dir,
            dataset,
            args.dense_model,
            "standard",
            args.dense_pooling,
        )
        summaries = {}
        for item in tqdm(items, desc=f"summarize {dataset}", unit="doc"):
            doc_id = str(item.get("doc_id") or item.get("id") or item.get("chunk_id") or "")
            if not doc_id:
                continue
            summaries[doc_id] = summarize_item(item, args.summary_chars, args.summary_sentences)
        out_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[done] wrote {out_path} docs={len(summaries)} source={source_key}")


if __name__ == "__main__":
    main()
