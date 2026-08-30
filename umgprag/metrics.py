from __future__ import annotations

import string
from collections import Counter
from typing import Sequence

import numpy as np

ARTICLES = {"a", "an", "the"}
PUNCT = set(string.punctuation)


def normalize_answer(text: str) -> str:
    no_punct = [ch for ch in str(text).lower() if ch not in PUNCT]
    tokens = "".join(no_punct).split()
    return " ".join(token for token in tokens if token not in ARTICLES)


def exact_match(prediction: str, answer: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(answer))


def f1_score(prediction: str, answer: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    ans_tokens = normalize_answer(answer).split()
    if not pred_tokens or not ans_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ans_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ans_tokens)
    return 2 * precision * recall / (precision + recall)


def answer_hit(answer: str, results: Sequence[dict]) -> bool:
    ans = normalize_answer(answer)
    if not ans:
        return False
    return any(ans in normalize_answer(row.get("text", "")) for row in results)


def generation_metrics(records: Sequence[dict], predictions: dict[str, str]) -> dict[str, float]:
    ems, f1s, recalls = [], [], []
    for rec in records:
        qid = str(rec.get("id", ""))
        answer = ((rec.get("output") or [{}])[0].get("answer", "") or "").strip()
        pred = predictions.get(qid, "")
        ems.append(exact_match(pred, answer))
        f1s.append(f1_score(pred, answer))
        recalls.append(int(bool(answer) and normalize_answer(answer) in normalize_answer(pred)))
    return {
        "exact_match": float(np.mean(ems)) if ems else 0.0,
        "f1": float(np.mean(f1s)) if f1s else 0.0,
        "answer_recall_generation": float(np.mean(recalls)) if recalls else 0.0,
    }

