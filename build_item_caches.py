#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from umgprag.data import split_sentences
from umgprag.indexes import dense_cache_key, write_items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build standard and chunked retrieval-unit item caches from a public corpus JSONL. "
            "Each corpus line should contain doc_id/id, title, and text/full_text."
        )
    )
    parser.add_argument("--dataset", required=True, choices=["nq", "hotpotqa"])
    parser.add_argument("--corpus_jsonl", required=True)
    parser.add_argument("--cache_dir", default="database_cache")
    parser.add_argument("--dense_models", nargs="+", default=["bert", "bge-m3", "qwen"])
    parser.add_argument("--dense_pooling", default="auto", choices=["auto", "mean", "cls", "eos"])
    parser.add_argument("--granularities", nargs="+", default=["standard", "2", "4", "8", "16", "32"])
    parser.add_argument("--max_docs", type=int, default=None)
    return parser.parse_args()


def iter_corpus(path: str | Path, max_docs: int | None = None) -> Iterable[dict]:
    count = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            doc_id = str(raw.get("doc_id") or raw.get("id") or raw.get("_id") or "")
            title = str(raw.get("title") or "")
            text = str(raw.get("text") or raw.get("full_text") or raw.get("contents") or "")
            if not doc_id or not text.strip():
                continue
            yield {"doc_id": doc_id, "title": title, "text": text}
            count += 1
            if max_docs is not None and count >= max_docs:
                break


def normalize_granularity(value: str) -> str | int:
    return value if value in {"standard", "doc", "document"} else int(value)


def chunk_document(doc: dict, granularity: int) -> list[dict]:
    sentences = split_sentences(doc["text"])
    if not sentences:
        sentences = [doc["text"]]
    chunks = []
    for idx in range(0, len(sentences), granularity):
        chunk = " ".join(sentences[idx : idx + granularity]).strip()
        if not chunk:
            continue
        title = doc.get("title", "")
        if title and title not in chunk[: max(20, len(title) + 4)]:
            text = f"{title}\n{chunk}"
        else:
            text = chunk
        chunks.append(
            {
                "chunk_id": f"{doc['doc_id']}:::{idx // granularity}",
                "doc_id": doc["doc_id"],
                "title": title,
                "text": text,
            }
        )
    return chunks


def build_items(corpus: list[dict], granularity: str | int) -> list[dict]:
    if str(granularity) in {"standard", "doc", "document"}:
        return [
            {
                "doc_id": doc["doc_id"],
                "title": doc.get("title", ""),
                "text": f"{doc.get('title', '')}\n{doc['text']}" if doc.get("title") else doc["text"],
            }
            for doc in corpus
        ]
    out: list[dict] = []
    for doc in corpus:
        out.extend(chunk_document(doc, int(granularity)))
    return out


def main() -> None:
    args = parse_args()
    corpus = list(iter_corpus(args.corpus_jsonl, args.max_docs))
    if not corpus:
        raise ValueError(f"No documents loaded from {args.corpus_jsonl}")

    root = Path(args.cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    for raw_granularity in args.granularities:
        granularity = normalize_granularity(raw_granularity)
        items = build_items(corpus, granularity)
        for dense_model in args.dense_models:
            key = dense_cache_key(args.dataset, dense_model, granularity, args.dense_pooling)
            path = root / f"{key}_items.jsonl"
            write_items(path, items)
            print(f"[done] {path} items={len(items)}")


if __name__ == "__main__":
    main()
