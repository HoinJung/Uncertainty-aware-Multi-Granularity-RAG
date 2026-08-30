from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

from .data import (
    DEFAULT_STANDARD_RAG_CONTEXT_CHARS,
    format_context,
    item_text_for_reader,
    load_summaries,
    rough_token_count,
)
from .indexes import (
    DenseEncoder,
    ScoreIndex,
    SpladeEncoder,
    build_dense_index_from_items,
    build_splade_index_from_items,
    dense_cache_key,
    load_canonical_items,
    load_dense_index,
    load_sparse_index,
    mode_from_granularity,
    sparse_cache_key,
)


def top_indices(scores: np.ndarray, topk: int) -> np.ndarray:
    k = min(int(topk), int(scores.shape[0]))
    if k <= 0:
        return np.asarray([], dtype=np.int64)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


def robust_softmax(scores: np.ndarray) -> np.ndarray:
    vals = np.asarray(scores, dtype=np.float32)
    if vals.size == 0:
        return vals
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = 1.4826 * mad
    if scale < 1e-6:
        scale = float(np.std(vals)) or 1.0
    z = np.clip((vals - med) / max(scale, 1e-6), -20.0, 20.0)
    z = z - float(np.max(z))
    exp = np.exp(z)
    return (exp / max(float(exp.sum()), 1e-12)).astype(np.float32)


def posterior_confidence(probs: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs[probs > 0]
    if probs.size <= 1:
        return 1.0
    entropy = -float(np.sum(probs * np.log(probs)))
    return float(max(0.0, min(1.0, 1.0 - entropy / math.log(probs.size))))


def normalize_rank_scores(indices: np.ndarray) -> dict[int, float]:
    if indices.size == 0:
        return {}
    weights = 1.0 / np.arange(1, indices.size + 1, dtype=np.float32)
    weights = weights / float(weights.sum())
    return {int(idx): float(w) for idx, w in zip(indices, weights)}


def apply_reader_text(
    rows: list[dict],
    summaries: dict[str, str] | None = None,
    context_max_chars: int = DEFAULT_STANDARD_RAG_CONTEXT_CHARS,
) -> list[dict]:
    out = []
    for row in rows:
        nr = dict(row)
        nr["text"] = item_text_for_reader(nr, summaries=summaries, context_max_chars=context_max_chars)
        out.append(nr)
    return out


class RetrievalStrategy:
    name = "base"

    def retrieve(self, question: str, topk: int = 5) -> list[dict]:
        raise NotImplementedError

    def retrieve_context(self, question: str, topk: int = 5) -> str:
        return format_context(self.retrieve(question, topk=topk))


@dataclass
class StrategyFactory:
    dataset: str
    dense_model: str = "bge-m3"
    sparse_model: str = "naver/splade-cocondenser-ensembledistil"
    cache_dir: str = "database_cache"
    device: str = "auto"
    dense_pooling: str = "auto"
    build_dense: bool = False
    build_sparse: bool = False
    dense_batch_size: int = 16
    splade_batch_size: int = 4

    def dense_index(self, granularity: int | str = "standard") -> ScoreIndex:
        key = dense_cache_key(self.dataset, self.dense_model, granularity, self.dense_pooling)
        try:
            return load_dense_index(self.cache_dir, key)
        except FileNotFoundError:
            if not self.build_dense:
                raise
            source_key, items = load_canonical_items(
                self.cache_dir,
                self.dataset,
                self.dense_model,
                granularity,
                self.dense_pooling,
            )
            print(f"[cache] Building dense cache {key} from items={source_key}")
            return build_dense_index_from_items(
                self.cache_dir,
                key,
                items,
                dense_model=self.dense_model,
                dense_pooling=self.dense_pooling,
                device=self.device,
                batch_size=self.dense_batch_size,
            )

    def sparse_index(self, granularity: int | str = 4) -> ScoreIndex:
        key = sparse_cache_key(self.dataset, self.sparse_model, granularity)
        try:
            return load_sparse_index(self.cache_dir, key)
        except FileNotFoundError:
            if not self.build_sparse:
                raise
            source_key, items = load_canonical_items(
                self.cache_dir,
                self.dataset,
                self.dense_model,
                granularity,
                self.dense_pooling,
            )
            print(f"[cache] Building sparse cache {key} from items={source_key}")
            return build_splade_index_from_items(
                self.cache_dir,
                key,
                items,
                sparse_model=self.sparse_model,
                device=self.device,
                batch_size=self.splade_batch_size,
            )


class DenseStandardRAG(RetrievalStrategy):
    name = "standard_rag"

    def __init__(self, factory: StrategyFactory):
        self.factory = factory
        self.index = factory.dense_index("standard")
        self.encoder = DenseEncoder(factory.dense_model, pooling=factory.dense_pooling, device=factory.device)

    def retrieve(self, question: str, topk: int = 5) -> list[dict]:
        q = self.encoder.encode([question], batch_size=1)[0]
        rows = self.index.topk_from_scores(self.index.scores(q), topk)
        return apply_reader_text(rows)


class DenseSummarizedRAG(DenseStandardRAG):
    name = "summarized_rag"

    def __init__(self, factory: StrategyFactory):
        super().__init__(factory)
        self.summaries = load_summaries(factory.cache_dir, factory.dataset)

    def retrieve(self, question: str, topk: int = 5) -> list[dict]:
        q = self.encoder.encode([question], batch_size=1)[0]
        rows = self.index.topk_from_scores(self.index.scores(q), topk)
        return apply_reader_text(rows, summaries=self.summaries)


class DenseLongRAG(DenseStandardRAG):
    name = "longrag"

    def __init__(self, factory: StrategyFactory, granularity: int = 32):
        self.factory = factory
        self.granularity = int(granularity)
        self.index = factory.dense_index(self.granularity)
        self.encoder = DenseEncoder(factory.dense_model, pooling=factory.dense_pooling, device=factory.device)

    def retrieve(self, question: str, topk: int = 5) -> list[dict]:
        q = self.encoder.encode([question], batch_size=1)[0]
        rows = self.index.topk_from_scores(self.index.scores(q), topk)
        return apply_reader_text(rows)


class SpladeOnlyRAG(RetrievalStrategy):
    name = "splade_only"

    def __init__(self, factory: StrategyFactory, granularity: int = 4):
        self.factory = factory
        self.granularity = granularity
        self.index = factory.sparse_index(granularity)
        self.encoder = SpladeEncoder(factory.sparse_model, device=factory.device)

    def retrieve(self, question: str, topk: int = 5) -> list[dict]:
        q = self.encoder.encode([question], batch_size=1)[0]
        rows = self.index.topk_from_scores(self.index.scores(q), topk)
        return apply_reader_text(rows)


class SimpleHybridRAG(RetrievalStrategy):
    name = "simple_hybrid_rrf"

    def __init__(self, factory: StrategyFactory, granularity: int = 4, rrf_k: float = 60.0):
        self.factory = factory
        self.granularity = granularity
        self.rrf_k = float(rrf_k)
        self.dense = factory.dense_index(granularity)
        self.sparse = factory.sparse_index(granularity)
        self.dense_encoder = DenseEncoder(factory.dense_model, pooling=factory.dense_pooling, device=factory.device)
        self.sparse_encoder = SpladeEncoder(factory.sparse_model, device=factory.device)
        self._assert_aligned()

    def _assert_aligned(self) -> None:
        if len(self.dense.items) != len(self.sparse.items):
            raise ValueError("Dense/sparse cache item count mismatch.")

    def retrieve(self, question: str, topk: int = 5) -> list[dict]:
        qd = self.dense_encoder.encode([question], batch_size=1)[0]
        qs = self.sparse_encoder.encode([question], batch_size=1)[0]
        ds = self.dense.scores(qd)
        ss = self.sparse.scores(qs)
        n = max(100, topk * 20)
        d_top = top_indices(ds, n)
        s_top = top_indices(ss, n)
        d_rank = {int(idx): rank for rank, idx in enumerate(d_top, start=1)}
        s_rank = {int(idx): rank for rank, idx in enumerate(s_top, start=1)}
        candidates = set(d_rank) | set(s_rank)
        fused = np.full(ds.shape, -np.inf, dtype=np.float32)
        for idx in candidates:
            fused[idx] = (1.0 / (self.rrf_k + d_rank.get(idx, n + 1))) + (
                1.0 / (self.rrf_k + s_rank.get(idx, n + 1))
            )
        rows = self.dense.topk_from_scores(fused, topk)
        return apply_reader_text(rows)


class CrossEncoderRerankerRAG(RetrievalStrategy):
    name = "reranker"

    def __init__(
        self,
        factory: StrategyFactory,
        granularity: int = 4,
        candidate_k: int = 100,
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
    ):
        self.factory = factory
        self.granularity = granularity
        self.candidate_k = int(candidate_k)
        self.index = factory.dense_index(granularity)
        self.encoder = DenseEncoder(factory.dense_model, pooling=factory.dense_pooling, device=factory.device)
        self.reranker_model = reranker_model
        self._reranker = None

    def _ensure_reranker(self):
        if self._reranker is not None:
            return self._reranker
        from sentence_transformers import CrossEncoder

        kwargs = {}
        if self.factory.device != "auto":
            kwargs["device"] = self.factory.device
        self._reranker = CrossEncoder(self.reranker_model, **kwargs)
        return self._reranker

    def retrieve(self, question: str, topk: int = 5) -> list[dict]:
        q = self.encoder.encode([question], batch_size=1)[0]
        candidates = self.index.topk_from_scores(self.index.scores(q), max(self.candidate_k, topk))
        reranker = self._ensure_reranker()
        pairs = [(question, row.get("text", "")) for row in candidates]
        scores = np.asarray(reranker.predict(pairs), dtype=np.float32).reshape(-1)
        order = np.argsort(-scores)[:topk]
        out = []
        for rank, pos in enumerate(order, start=1):
            row = dict(candidates[int(pos)])
            row["rank"] = rank
            row["score"] = float(scores[int(pos)])
            out.append(row)
        return apply_reader_text(out)


class UMGRetrievalStrategy(RetrievalStrategy):
    name = "umg_hybrid"

    def __init__(
        self,
        factory: StrategyFactory,
        granularities: Sequence[int] = (2, 4, 8, 16, 32),
        context_budget_tokens: int = 900,
    ):
        self.factory = factory
        self.granularities = tuple(int(g) for g in granularities)
        self.context_budget_tokens = int(context_budget_tokens)
        self.dense_indexes = {g: factory.dense_index(g) for g in self.granularities}
        self.sparse_indexes = {g: factory.sparse_index(g) for g in self.granularities}
        self.dense_encoder = DenseEncoder(factory.dense_model, pooling=factory.dense_pooling, device=factory.device)
        self.sparse_encoder = SpladeEncoder(factory.sparse_model, device=factory.device)
        self._assert_aligned()

    def _assert_aligned(self) -> None:
        for g in self.granularities:
            if len(self.dense_indexes[g].items) != len(self.sparse_indexes[g].items):
                raise ValueError(f"Dense/sparse item count mismatch for chunk_{g}.")

    def _granularity_candidates(
        self,
        granularity: int,
        dense_scores: np.ndarray,
        sparse_scores: np.ndarray,
        candidate_k: int,
    ) -> list[dict]:
        d_idx = top_indices(dense_scores, candidate_k)
        s_idx = top_indices(sparse_scores, candidate_k)
        d_probs = robust_softmax(dense_scores[d_idx])
        s_probs = robust_softmax(sparse_scores[s_idx])
        dense_conf = posterior_confidence(d_probs)
        sparse_conf = posterior_confidence(s_probs)
        d_map = {int(idx): float(prob) for idx, prob in zip(d_idx, d_probs)}
        s_map = {int(idx): float(prob) for idx, prob in zip(s_idx, s_probs)}
        denom = max(dense_conf + sparse_conf, 1e-9)
        rows = []
        for idx in set(d_map) | set(s_map):
            item = dict(self.dense_indexes[granularity].items[idx])
            item["index"] = int(idx)
            item["granularity"] = granularity
            item["dense_probability"] = d_map.get(idx, 0.0)
            item["sparse_probability"] = s_map.get(idx, 0.0)
            item["dense_confidence"] = dense_conf
            item["sparse_confidence"] = sparse_conf
            item["score"] = (dense_conf * d_map.get(idx, 0.0) + sparse_conf * s_map.get(idx, 0.0)) / denom
            item["doc_id"] = str(item.get("doc_id") or str(item.get("chunk_id", "")).split(":::", 1)[0])
            rows.append(item)
        return rows

    def retrieve(self, question: str, topk: int = 5) -> list[dict]:
        qd = self.dense_encoder.encode([question], batch_size=1)[0]
        qs = self.sparse_encoder.encode([question], batch_size=1)[0]
        candidate_k = max(50, topk * 20)
        all_rows = []
        for granularity in self.granularities:
            dense_index = self.dense_indexes[granularity]
            sparse_index = self.sparse_indexes[granularity]
            all_rows.extend(
                self._granularity_candidates(
                    granularity,
                    dense_index.scores(qd),
                    sparse_index.scores(qs),
                    candidate_k=candidate_k,
                )
            )

        # Budget-aware utility: use posterior evidence per token. This selects
        # chunk size per query without hand-tuned alpha/beta/thresholds.
        for row in all_rows:
            text = row.get("text", "")
            row["token_cost"] = rough_token_count(text)
            row["utility"] = float(row["score"]) / max(1.0, math.sqrt(float(row["token_cost"])))

        all_rows.sort(key=lambda r: (r["utility"], r["score"]), reverse=True)
        selected = []
        used_tokens = 0
        seen_exact = set()
        for row in all_rows:
            exact_key = (row.get("chunk_id"), row.get("text", "")[:80])
            if exact_key in seen_exact:
                continue
            cost = int(row["token_cost"])
            if selected and used_tokens + cost > self.context_budget_tokens:
                continue
            nr = dict(row)
            nr["rank"] = len(selected) + 1
            selected.append(nr)
            seen_exact.add(exact_key)
            used_tokens += cost
            if len(selected) >= topk:
                break
        return apply_reader_text(selected)


class UMGPRetrievalStrategy(UMGRetrievalStrategy):
    name = "umgp_hybrid"

    def __init__(
        self,
        factory: StrategyFactory,
        granularities: Sequence[int] = (2, 4, 8, 16, 32),
        context_budget_tokens: int = 900,
        parent_granularity: int = 8,
    ):
        super().__init__(factory, granularities=granularities, context_budget_tokens=context_budget_tokens)
        self.parent_granularity = int(parent_granularity)
        self.items_by_chunk_id = {
            granularity: {
                str(item.get("chunk_id")): (idx, item)
                for idx, item in enumerate(index.items)
                if item.get("chunk_id") is not None
            }
            for granularity, index in self.dense_indexes.items()
        }

    @staticmethod
    def _chunk_parts(row: dict) -> tuple[str, int] | None:
        chunk_id = row.get("chunk_id")
        if chunk_id is None:
            return None
        raw = str(chunk_id)
        if ":::" not in raw:
            return None
        doc_id, chunk_idx = raw.rsplit(":::", 1)
        try:
            return doc_id, int(chunk_idx)
        except ValueError:
            return None

    @classmethod
    def _span(cls, row: dict) -> tuple[str, int, int] | None:
        parts = cls._chunk_parts(row)
        if parts is None:
            return None
        granularity = row.get("granularity")
        if granularity is None:
            return None
        doc_id, chunk_idx = parts
        size = int(granularity)
        return doc_id, chunk_idx * size, chunk_idx * size + size

    @staticmethod
    def _overlap_ratio(a: tuple[str, int, int], b: tuple[str, int, int]) -> float:
        if a[0] != b[0]:
            return 0.0
        overlap = max(0, min(a[2], b[2]) - max(a[1], b[1]))
        if overlap <= 0:
            return 0.0
        return overlap / max(1, min(a[2] - a[1], b[2] - b[1]))

    def _promote_to_parent(self, row: dict) -> dict:
        granularity = int(row.get("granularity", 0) or 0)
        if granularity <= 0 or granularity >= self.parent_granularity:
            return row
        parts = self._chunk_parts(row)
        if parts is None:
            return row
        doc_id, chunk_idx = parts
        parent_idx = (chunk_idx * granularity) // self.parent_granularity
        parent_chunk_id = f"{doc_id}:::{parent_idx}"
        parent = self.items_by_chunk_id.get(self.parent_granularity, {}).get(parent_chunk_id)
        if parent is None:
            return row

        parent_index, parent_item = parent
        promoted = dict(parent_item)
        promoted.update(
            {
                "index": parent_index,
                "granularity": self.parent_granularity,
                "score": float(row.get("score", 0.0)),
                "dense_probability": row.get("dense_probability", 0.0),
                "sparse_probability": row.get("sparse_probability", 0.0),
                "dense_confidence": row.get("dense_confidence", 0.0),
                "sparse_confidence": row.get("sparse_confidence", 0.0),
                "doc_id": str(parent_item.get("doc_id") or doc_id),
                "source_chunk_id": row.get("chunk_id"),
                "source_granularity": granularity,
                "promoted_from_granularity": granularity,
                "promoted_to_granularity": self.parent_granularity,
            }
        )
        return promoted

    def _aggregate_promoted_rows(self, rows: list[dict]) -> list[dict]:
        aggregated: dict[tuple[int, str, str], dict] = {}
        for row in rows:
            promoted = self._promote_to_parent(row)
            key = (
                int(promoted.get("granularity", -1)),
                str(promoted.get("chunk_id", "")),
                str(promoted.get("text", ""))[:80],
            )
            existing = aggregated.get(key)
            if existing is None:
                nr = dict(promoted)
                nr["evidence_count"] = 1
                nr["source_chunks"] = [promoted.get("source_chunk_id") or promoted.get("chunk_id")]
                nr["source_granularities"] = [promoted.get("source_granularity") or promoted.get("granularity")]
                aggregated[key] = nr
                continue

            old_score = float(existing.get("score", 0.0))
            new_score = float(promoted.get("score", 0.0))
            existing["score"] = 1.0 - ((1.0 - old_score) * (1.0 - new_score))
            existing["evidence_count"] = int(existing.get("evidence_count", 1)) + 1
            existing["source_chunks"].append(promoted.get("source_chunk_id") or promoted.get("chunk_id"))
            existing["source_granularities"].append(promoted.get("source_granularity") or promoted.get("granularity"))
        return list(aggregated.values())

    def retrieve(self, question: str, topk: int = 5) -> list[dict]:
        qd = self.dense_encoder.encode([question], batch_size=1)[0]
        qs = self.sparse_encoder.encode([question], batch_size=1)[0]
        candidate_k = max(50, topk * 20)
        all_rows = []
        for granularity in self.granularities:
            dense_index = self.dense_indexes[granularity]
            sparse_index = self.sparse_indexes[granularity]
            all_rows.extend(
                self._granularity_candidates(
                    granularity,
                    dense_index.scores(qd),
                    sparse_index.scores(qs),
                    candidate_k=candidate_k,
                )
            )

        all_rows = self._aggregate_promoted_rows(all_rows)
        for row in all_rows:
            text = row.get("text", "")
            row["token_cost"] = rough_token_count(text)
            row["utility"] = float(row["score"]) / max(1.0, math.sqrt(float(row["token_cost"])))

        all_rows.sort(key=lambda r: (r["utility"], r["score"]), reverse=True)
        selected = []
        selected_spans = []
        used_tokens = 0
        seen_exact = set()
        for row in all_rows:
            exact_key = (row.get("chunk_id"), row.get("text", "")[:80])
            if exact_key in seen_exact:
                continue
            span = self._span(row)
            if span is not None and any(self._overlap_ratio(span, old_span) >= 0.75 for old_span in selected_spans):
                continue
            cost = int(row["token_cost"])
            if selected and used_tokens + cost > self.context_budget_tokens:
                continue
            nr = dict(row)
            nr["rank"] = len(selected) + 1
            selected.append(nr)
            seen_exact.add(exact_key)
            if span is not None:
                selected_spans.append(span)
            used_tokens += cost
            if len(selected) >= topk:
                break
        return apply_reader_text(selected)


def build_strategy(
    method: str,
    factory: StrategyFactory,
    granularity: int = 4,
    umg_granularities: Sequence[int] = (2, 4, 8, 16, 32),
    reranker_model: str = "BAAI/bge-reranker-v2-m3",
    context_budget_tokens: int = 900,
) -> RetrievalStrategy:
    if method == "standard_rag":
        return DenseStandardRAG(factory)
    if method == "summarized_rag":
        return DenseSummarizedRAG(factory)
    if method == "longrag":
        return DenseLongRAG(factory, granularity=32)
    if method == "splade_only":
        return SpladeOnlyRAG(factory, granularity=granularity)
    if method == "simple_hybrid":
        return SimpleHybridRAG(factory, granularity=granularity)
    if method == "reranker":
        return CrossEncoderRerankerRAG(factory, granularity=granularity, reranker_model=reranker_model)
    if method in {"umg", "umg_hybrid"}:
        return UMGRetrievalStrategy(
            factory,
            granularities=umg_granularities,
            context_budget_tokens=context_budget_tokens,
        )
    if method in {"umgp", "umgp_hybrid"}:
        return UMGPRetrievalStrategy(
            factory,
            granularities=umg_granularities,
            context_budget_tokens=context_budget_tokens,
        )
    raise ValueError(f"Unknown method: {method}")
