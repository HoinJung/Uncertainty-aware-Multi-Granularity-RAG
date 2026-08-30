from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, List

DEFAULT_STANDARD_RAG_CONTEXT_CHARS = 5000


def truncate_text(text: str, max_chars: int = DEFAULT_STANDARD_RAG_CONTEXT_CHARS) -> str:
    if not text:
        return ""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def load_validation_data(dataset: str, data_root: str | Path = "kilt_data_processing") -> list[dict]:
    path = Path(data_root) / dataset / "validation.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing validation file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def records_with_gold_answer(records: Iterable[dict]) -> list[dict]:
    out = []
    for rec in records:
        outputs = rec.get("output") or []
        if outputs and str(outputs[0].get("answer", "")).strip():
            out.append(rec)
    return out


def split_sentences(text: str) -> list[str]:
    if not text or not text.strip():
        return [text] if text else []
    pattern = r"(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])(?=\n\s*[A-Z])|(?<=[.!?])(?=\Z)"
    parts = [part.strip() for part in re.split(pattern, text) if part.strip()]
    return parts or [text]


def format_context(results: list[dict]) -> str:
    parts = []
    for row in results:
        doc_id = row.get("doc_id", "")
        title = row.get("title", "")
        text = row.get("text", "")
        if title:
            parts.append(f"[Document {doc_id}]\n{title}\n{text}")
        else:
            parts.append(f"[Document {doc_id}]\n{text}")
    return "\n\n".join(parts)


def item_text_for_embedding(item: dict) -> str:
    title = item.get("title", "") or ""
    text = item.get("full_text") or item.get("text", "") or ""
    return f"{title}\n{text}" if title and title not in text[: max(20, len(title) + 4)] else text


def item_text_for_reader(
    item: dict,
    summaries: dict[str, str] | None = None,
    context_max_chars: int = DEFAULT_STANDARD_RAG_CONTEXT_CHARS,
) -> str:
    if summaries:
        doc_id = str(item.get("doc_id") or str(item.get("chunk_id", "")).split(":::", 1)[0])
        summary = summaries.get(doc_id)
        if summary:
            return summary
    return truncate_text(item.get("text", "") or item.get("full_text", ""), context_max_chars)


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_summaries(cache_dir: str | Path, dataset: str) -> dict[str, str]:
    path = Path(cache_dir) / f"{dataset}_falcon_summaries.json"
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def rough_token_count(text: str) -> int:
    # A stable local proxy is enough for context-budget selection.
    return max(1, len(text.split()))

